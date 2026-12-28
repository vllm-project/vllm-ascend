# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Role-tiered residency policy of the Ascend HiSparse coordinator.

Ported from the role-tiered tests of vLLM's ``tests/v1/core/test_prefix_caching.py``,
on vLLM's unmodified ``HiSparseCoordinator`` base: follower pages are released
before leader pages, and leader pages only as the pool needs them.
"""

from dataclasses import replace
from math import lcm

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager, Request
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseHostManager,
    HiSparseHotManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
)

from vllm_ascend.hisparse.tiered.coordinator import (
    get_ascend_hisparse_coordinator,
)
from vllm_ascend.hisparse.tiered.spec import AscendHiSparsePageSpec
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

HISPARSE_BLOCK_SIZE = 16


@pytest.fixture(autouse=True)
def _init_none_hash():
    init_none_hash(sha256)


def make_request(request_id: str, prompt_token_ids: list[int], block_size: int, hash_fn) -> Request:
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, hash_fn),
    )


def _new_kv_cache_group(layer_names: list[str], spec: KVCacheSpec, manager_config=None, **kwargs) -> KVCacheGroup:
    """Group spec from a bare spec and the manager serving it."""
    layer = KVCacheLayerConfig(manager_config or FullAttentionManager.config(), spec)
    return KVCacheGroup(
        dict.fromkeys(layer_names, layer.spec),
        layer.manager_config,
        layer.spec.block_size,
        layer.spec.dcp_sharded,
        **kwargs,
    )


def make_hisparse_kv_cache_config(
    num_blocks: int,
    host_num_blocks: int,
    *,
    num_resident_groups: int = 1,
    residency_classes: tuple[str, ...] | None = None,
) -> KVCacheConfig:
    """HiSparse groups; with ``residency_classes`` one resident/hot pair per
    class instead of ``num_resident_groups`` unclassified pairs."""
    if residency_classes is not None:
        num_resident_groups = len(residency_classes)
    else:
        residency_classes = ("leader",) * num_resident_groups
    source_spec = AttentionSpec(
        block_size=HISPARSE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    groups = [
        _new_kv_cache_group(["source"], source_spec, HiSparseHostManager.config(), host_resident=True),
        _new_kv_cache_group(["indexer"], source_spec, enable_kv_transfer=False, role=KVCacheGroupRole.HISPARSE_INDEXER),
    ]
    groups.append(
        _new_kv_cache_group(
            ["device"],
            AscendHiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
                residency_class=residency_classes[0],
            ),
            HiSparseDeviceManager.config(),
            enable_kv_transfer=False,
        )
    )
    groups.append(
        _new_kv_cache_group(
            ["hot"],
            AscendHiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
                residency_class=residency_classes[0],
            ),
            HiSparseHotManager.config(blocks_per_request=2),
            enable_kv_transfer=False,
        )
    )
    for group_idx in range(1, num_resident_groups):
        residency_class = residency_classes[group_idx]
        groups.extend(
            replace(
                group,
                kv_cache_specs={
                    f"{name}_{group_idx}": replace(spec, residency_class=residency_class)
                    for name, spec in group.kv_cache_specs.items()
                },
            )
            for group in groups[2:4]
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=host_num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def make_kv_cache_manager(kv_cache_config: KVCacheConfig, **kwargs) -> KVCacheManager:
    """Build a `KVCacheManager` bound to the Ascend HiSparse coordinator,
    deriving `scheduler_block_size` from the group block sizes."""
    kwargs.setdefault("scheduler_block_size", lcm(*(g.block_size for g in kv_cache_config.kv_cache_groups)))
    num_reprefillable_tokens = kwargs.pop("num_reprefillable_tokens", None)
    manager = KVCacheManager(kv_cache_config, **kwargs)
    get_ascend_hisparse_coordinator(manager, num_reprefillable_tokens=num_reprefillable_tokens)
    return manager


def make_hisparse_kv_cache_manager(
    num_blocks: int,
    host_num_blocks: int,
    *,
    max_model_len: int = 128,
    max_in_flight_tokens: int | None = None,
    enable_caching: bool = False,
    num_reprefillable_tokens: int = 0,
    **config_kwargs,
) -> KVCacheManager:
    config = make_hisparse_kv_cache_config(num_blocks, host_num_blocks, **config_kwargs)
    return make_kv_cache_manager(
        config,
        max_model_len=max_model_len,
        max_in_flight_tokens=max_in_flight_tokens,
        enable_caching=enable_caching,
        hash_block_size=HISPARSE_BLOCK_SIZE,
        num_reprefillable_tokens=num_reprefillable_tokens,
    )


def _allocate_scheduled(
    manager: KVCacheManager, request: Request, num_new_tokens: int, **kwargs
) -> KVCacheBlocks | None:
    """`allocate_slots` plus the per-step residency work the connector runs."""
    blocks = manager.allocate_slots(request, num_new_tokens, **kwargs)
    if blocks is None:
        return blocks
    num_computed_tokens = min(request.num_computed_tokens, manager.max_model_len)
    num_tokens = min(num_computed_tokens + num_new_tokens, request.num_tokens)
    get_ascend_hisparse_coordinator(manager).advance_scheduled([(request.request_id, num_tokens)])
    return blocks


def _publish_hisparse_pages(manager: KVCacheManager) -> None:
    """Ack all planned transfers so host pages publish to the prefix cache."""
    command = get_ascend_hisparse_coordinator(manager).build_transfer_command()
    assert command is not None
    counts = {transfer.transfer_id: 1 for transfer in command.page_transfers}
    get_ascend_hisparse_coordinator(manager).update_transfers(counts, counts)


def _drain_hisparse_pool_to(manager: KVCacheManager, free_blocks: int) -> list:
    """Hold pool blocks so that only ``free_blocks`` remain free."""
    pool = manager.block_pool
    return pool.get_new_blocks(pool.get_num_free_blocks() - free_blocks)


def _demote_to_follower_release(manager: KVCacheManager, request: Request):
    """Take a clean 6-page request from level 1 to level 2 with its follower
    hot region allocated; return the coordinator state."""
    tokens = request.num_tokens
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    _publish_hisparse_pages(manager)
    coordinator = get_ascend_hisparse_coordinator(manager)
    state = coordinator.request_states[request.request_id]
    assert state.level == 1
    assert coordinator.read_from_host_watermark == 20
    assert coordinator.leader_watermark == 10
    _drain_hisparse_pool_to(manager, 15)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.level == 2
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert all(hot.has_hot_buffer(request.request_id) for hot in coordinator.hot_managers_by_class["follower"])
    return coordinator, state


def test_hisparse_role_tiered_releases_follower_pages_before_leader_pages():
    """Under moderate pressure only follower pages return to the pool; the
    leader class keeps every page pinned until the pool runs lower still."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower"))
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    coordinator, state = _demote_to_follower_release(manager, request)
    rid = request.request_id
    leader, follower = (coordinator.device_managers_by_class[c][0] for c in ("leader", "follower"))
    leader_hot, follower_hot = (coordinator.hot_managers_by_class[c][0] for c in ("leader", "follower"))

    assert leader_hot.hot_buffer_requests == set()
    assert not leader_hot.has_hot_buffer(rid)
    # The two tail pages stay pinned; pages 0-3 are released for followers only.
    assert state.class_pages("follower").released_pages == {0, 1, 2, 3}
    assert state.class_pages("leader").released_pages == set()
    assert state.class_pages("leader").pinned_host_synced_pages == {0, 1, 2, 3, 4, 5}
    assert [b.ref_cnt for b in follower.get_residency_row(rid)[:4]] == [0, 0, 0, 0]
    assert [b.ref_cnt for b in leader.get_residency_row(rid)] == [1] * 6
    # Released pages stay readable until the pool reuses them, so the worker
    # still sees the follower block ids.
    update = coordinator.take_residency_updates([rid])
    assert all(update[rid].block_ids[0]) and all(update[rid].block_ids[1])

    # Lower pressure still: the leader class follows.
    _drain_hisparse_pool_to(manager, 9)
    assert _allocate_scheduled(manager, request, num_new_tokens=request.num_tokens)
    assert state.level == 3
    assert leader_hot.hot_buffer_requests == {rid}
    assert _allocate_scheduled(manager, request, num_new_tokens=request.num_tokens)
    assert leader_hot.has_hot_buffer(rid)
    assert state.class_pages("leader").released_pages == {0, 1, 2, 3}
    assert [b.ref_cnt for b in leader.get_residency_row(rid)[:4]] == [0, 0, 0, 0]


@pytest.mark.parametrize("shared_leader_pages", [(), (3,)])
def test_hisparse_role_tiered_allocation_releases_the_leaders_it_counts(
    shared_leader_pages,
):
    """The hot-first allocation hook must free what it counts as reclaimable.

    With a follower class the residency update keeps leader pages pinned, so
    the hook itself releases the leader pages the allocation needs, tail
    first; the active tail stays. Releasing a page whose block is shared
    frees nothing, so the hook goes on to the next page rather than trust
    the page count.
    """
    manager = make_hisparse_kv_cache_manager(
        8 + 10 * 2,
        32,
        max_model_len=256,
        max_in_flight_tokens=8 * HISPARSE_BLOCK_SIZE,
        residency_classes=("leader", "follower"),
        enable_caching=True,
    )
    request = make_request("transition", list(range(8 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, 6 * HISPARSE_BLOCK_SIZE, full_sequence_must_fit=True) is not None
    request.num_computed_tokens = 6 * HISPARSE_BLOCK_SIZE
    coordinator = get_ascend_hisparse_coordinator(manager)
    _publish_hisparse_pages(manager)
    # The follower pages outside the tail have a second owner, so only the
    # leader pages can fund the allocation.
    follower = coordinator.device_managers_by_class["follower"][0]
    manager.block_pool.touch(follower.get_residency_pages(request.request_id, (0, 1, 2, 3)))
    leader = coordinator.device_managers_by_class["leader"][0]
    manager.block_pool.touch(leader.get_residency_pages(request.request_id, shared_leader_pages))
    for hot in coordinator.hot_managers:
        hot.request_hot_buffer(request.request_id)
    free = manager.block_pool.get_num_free_blocks()
    gross_budget = 2 + 4 * 2
    assert 2 * 2 <= free < gross_budget
    assert coordinator.get_num_releasable_blocks(request.request_id) == (4 - len(shared_leader_pages))

    blocks = manager.allocate_slots(request, 2 * HISPARSE_BLOCK_SIZE)

    assert blocks is not None
    state = coordinator.request_states[request.request_id]
    leaders = state.class_pages("leader")
    # Tail first, and only as many as the allocation needs: page 3 alone
    # covers the deficit, unless its block is shared and frees nothing, in
    # which case page 2 goes too (the pool may already have reused them).
    released = {3} | set(shared_leader_pages and (2,))
    assert released <= leaders.released_pages | leaders.evicted_pages
    assert leaders.pinned_host_synced_pages == {0, 1, 2, 4, 5} - released
    assert state.class_pages("follower").pinned_host_synced_pages == {4, 5}
    assert manager.block_pool.get_num_free_blocks() == free + 1 - gross_budget


def test_hisparse_role_tiered_releases_leader_pages_only_as_needed():
    """At level 3 the leader class keeps its pages while the pool holds the
    leader reserve; a shortfall releases just enough of the newest pages to
    reach it, and nothing more while the pool stays above it."""
    manager = make_hisparse_kv_cache_manager(200, 64, max_model_len=2048, residency_classes=("leader", "follower"))
    request = make_request("request", list(range(30 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    rid = request.request_id
    tokens = request.num_tokens
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    _publish_hisparse_pages(manager)
    # Moderate pressure releases the follower class only.
    _drain_hisparse_pool_to(manager, 15)
    coordinator = get_ascend_hisparse_coordinator(manager)
    state = coordinator.request_states[rid]
    leader = coordinator.device_managers_by_class["leader"][0]
    leader_hot = coordinator.hot_managers_by_class["leader"][0]
    reserve = coordinator.leader_reserve
    for _ in range(4):
        # Level 2 asks for the follower hot region; once it exists, every
        # clean follower page is released and newly published pages follow.
        assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
        _publish_hisparse_pages(manager)
    assert state.level == 2 and leader_hot.hot_buffer_requests == set()
    assert state.class_pages("follower").released_pages == set(range(28))
    assert state.class_pages("leader").pinned_host_synced_pages == set(range(30))

    _drain_hisparse_pool_to(manager, 9)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.level == 3 and leader_hot.hot_buffer_requests == {rid}
    # The leader hot region is allocated in this step; the leaders released
    # right after it are exactly what the pool lacked.
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert leader_hot.has_hot_buffer(rid)
    pages = state.class_pages("leader")
    released = len(pages.released_pages)
    free = manager.block_pool.get_num_free_blocks()
    assert 0 < released < 28
    assert free - released < reserve <= free
    # Newest first; the two tail pages and the head stay pinned.
    assert pages.released_pages == set(range(28 - released, 28))
    assert pages.pinned_host_synced_pages == set(range(28 - released)) | {28, 29}
    assert [b.ref_cnt for b in leader.get_residency_row(rid)[: 28 - released]] == [1] * (28 - released)

    # No pressure: the next step releases nothing more.
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.class_pages("leader").released_pages == pages.released_pages
    # New pressure releases exactly the shortfall, again newest first.
    _drain_hisparse_pool_to(manager, reserve - 3)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.class_pages("leader").released_pages == set(range(28 - released - 3, 28))
    assert manager.block_pool.get_num_free_blocks() >= reserve


def test_hisparse_role_tiered_loses_only_the_reused_class():
    """A block the pool reuses under a level-2 request drops that page for its
    class only; the leader class keeps reading its own copy."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower"))
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    coordinator, state = _demote_to_follower_release(manager, request)
    rid = request.request_id
    coordinator.take_residency_updates([rid])
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks())

    scheduled = ((rid, request.num_tokens - 1, 1),)
    assert coordinator.all_pages_on_device_by_class(scheduled) == {
        "leader": True,
        "follower": False,
    }
    assert coordinator.all_context_pages_on_device(scheduled) is False
    update = coordinator.take_residency_updates([rid])
    leader_ids, follower_ids = update[rid].block_ids
    assert update[rid].pages == [0, 1, 2, 3]
    assert all(leader_ids), "the leader class keeps reading its own copy"
    assert follower_ids == [0, 0, 0, 0]
    assert state.level == 2


def test_hisparse_role_tiered_new_clean_page_follows_the_level():
    """A page whose host copy completes after the demotion is released for the
    classes the request has already demoted past, and pinned for the others."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower"))
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    tokens = request.num_tokens
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    coordinator = get_ascend_hisparse_coordinator(manager)
    state = coordinator.request_states[request.request_id]
    _drain_hisparse_pool_to(manager, 15)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.level == 2
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)

    _publish_hisparse_pages(manager)

    assert state.class_pages("follower").pinned_host_synced_pages == {4, 5}
    assert state.class_pages("follower").released_pages == {0, 1, 2, 3}
    assert state.class_pages("leader").pinned_host_synced_pages == {0, 1, 2, 3, 4, 5}


def test_hisparse_unclassified_layout_skips_the_follower_level():
    """Without follower groups the policy demotes straight to level 3."""
    manager = make_hisparse_kv_cache_manager(200, 64)
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    tokens = request.num_tokens
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    _publish_hisparse_pages(manager)
    coordinator = get_ascend_hisparse_coordinator(manager)
    state = coordinator.request_states[request.request_id]
    assert coordinator.follower_resident_managers == ()
    _drain_hisparse_pool_to(manager, 15)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.level == 3
    assert all(hot.hot_buffer_requests == {request.request_id} for hot in coordinator.hot_managers)
    assert _allocate_scheduled(manager, request, num_new_tokens=tokens)
    assert state.class_pages("leader").released_pages == {0, 1, 2, 3}


def test_hisparse_role_tiered_partial_class_loss_keeps_the_other_groups_readable():
    """Losing a page in one group of a class leaves the class's other groups
    reading their unpinned copies; freeing the request later must not unpin
    those copies twice."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower", "follower"))
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    coordinator, state = _demote_to_follower_release(manager, request)
    rid = request.request_id
    first, second = coordinator.device_managers_by_class["follower"]
    coordinator.take_residency_updates([rid])
    pool = manager.block_pool
    unpinned = [b for m in (first, second) for b in m.get_residency_row(rid)[:4]]
    assert len(unpinned) == 8 and all(b.ref_cnt == 0 for b in unpinned)
    # Unpinned blocks join the tail of the free queue in unpin order, so the
    # first one handed out is page 3 of the first follower group.
    pool.get_new_blocks(pool.get_num_free_blocks() - 8 + 1)
    assert first.get_device_page(rid, 3) is None
    assert second.get_device_page(rid, 3) is not None
    assert 3 in state.class_pages("follower").released_pages
    update = coordinator.take_residency_updates([rid])
    assert update[rid].pages == [3]
    leader_ids, first_ids, second_ids = update[rid].block_ids
    assert leader_ids and first_ids == [0] and second_ids

    held = [b for b in pool.blocks if b.ref_cnt > 0 and not b.is_null]
    live_rows = [m.get_residency_row(rid) for m in coordinator.device_managers]
    live_rows += [m.req_to_blocks.get(rid, []) for m in coordinator.hot_managers]
    request_block_ids = {b.block_id for row in live_rows for b in row if not b.is_null}
    request_block_ids |= set(manager.get_block_ids(rid)[1])
    manager.free(request)
    pool.free_blocks([b for b in held if b.block_id not in request_block_ids])
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_hisparse_role_tiered_free_returns_every_block_once():
    """After a full demotion and pool reuse, freeing the request hands every
    block back exactly once: no double free and no leak."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower"))
    request = make_request("request", list(range(6 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256)
    coordinator, state = _demote_to_follower_release(manager, request)
    _drain_hisparse_pool_to(manager, 9)
    assert _allocate_scheduled(manager, request, num_new_tokens=request.num_tokens)
    assert _allocate_scheduled(manager, request, num_new_tokens=request.num_tokens)
    assert state.level == 3
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert _allocate_scheduled(manager, request, num_new_tokens=request.num_tokens)
    rid = request.request_id
    held = [b for b in pool.blocks if b.ref_cnt > 0 and not b.is_null]
    # The blocks the request still owns: live resident pages, hot regions and
    # indexer pages. Lost pages belong to the drain now.
    live_rows = [m.get_residency_row(rid) for m in coordinator.device_managers]
    live_rows += [m.req_to_blocks.get(rid, []) for m in coordinator.hot_managers]
    request_block_ids = {b.block_id for row in live_rows for b in row if not b.is_null}
    request_block_ids |= set(manager.get_block_ids(rid)[1])

    manager.free(request)
    assert coordinator.request_states.get(rid) is None
    # Everything except the drain is back in the pool: freed exactly once.
    drain = [b for b in held if b.block_id not in request_block_ids]
    pool.free_blocks(drain)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def allocate_external_prefix(manager: KVCacheManager, request: Request, num_tokens: int):
    """Reserve the request's device pages for a prefix an external load fills."""
    return manager.allocate_slots(
        request,
        0,
        num_external_computed_tokens=num_tokens,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )


@pytest.mark.parametrize("has_room", [True, False])
def test_import_pages_the_pool_cannot_promote_are_host_only(has_room):
    """An import lands on host; spare GPU blocks bring its pages back as
    host-synced copies. Pages the pool had no room for never get a device
    copy and read from host like evicted ones, but no eviction counts them:
    the residency log reports them separately."""
    manager = make_hisparse_kv_cache_manager(256, 16)
    num_tokens = 4 * HISPARSE_BLOCK_SIZE + 1
    request = make_request("import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
    assert allocate_external_prefix(manager, request, num_tokens) is not None
    coordinator = get_ascend_hisparse_coordinator(manager)
    if not has_room:
        _drain_hisparse_pool_to(manager, coordinator.read_from_host_watermark)

    coordinator.finish_host_import(request.request_id, failed=False)
    # The promoted pages become device copies once their restores complete.
    _publish_hisparse_pages(manager)

    state = coordinator.request_states[request.request_id]
    promoted = 4 if has_room else 0
    on_device = set()
    for pages in state.classes.values():
        on_device.update(pages.pinned_host_synced_pages, pages.released_pages)
    assert on_device == set(range(promoted))
    assert coordinator._host_only_pages(state) == 4 - promoted
    assert all(not pages.evicted_pages for pages in state.classes.values())

    manager.free(request)


@pytest.mark.parametrize(
    ("spare_blocks", "leader_pages", "follower_pages"),
    [
        # Room for one leader block per page: every leader page, no follower.
        (4, {0, 1, 2, 3}, set()),
        # Two blocks of leftover complete the first two pages.
        (6, {0, 1, 2, 3}, {0, 1}),
        # Room for the whole prefix in both classes.
        (8, {0, 1, 2, 3}, {0, 1, 2, 3}),
    ],
)
def test_tiered_import_promotes_leaders_before_followers(spare_blocks, leader_pages, follower_pages):
    """An import lands on host. Core promotes a page for every device group at
    once; with followers the leaders go first, so one block per page keeps the
    leaders of the whole prefix resident while the followers stay host-only,
    and only leftover blocks complete pages from the head."""
    manager = make_hisparse_kv_cache_manager(200, 64, residency_classes=("leader", "follower"))
    num_tokens = 4 * HISPARSE_BLOCK_SIZE + 1
    request = make_request("import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
    assert allocate_external_prefix(manager, request, num_tokens) is not None
    coordinator = get_ascend_hisparse_coordinator(manager)
    _drain_hisparse_pool_to(manager, coordinator.read_from_host_watermark + spare_blocks)

    coordinator.finish_host_import(request.request_id, failed=False)

    # The restores: the tail page for both classes, then the promoted pages
    # with the null block (id 0) for the class the spare did not reach.
    restores = {
        pending.page[1]: pending.device_blocks
        for pending in coordinator.pending_transfers.values()
        if pending.is_restore
    }
    assert set(restores) == {0, 1, 2, 3, 4}
    for page_idx in range(4):
        leader_block, follower_block = restores[page_idx]
        assert (leader_block.block_id != 0) is (page_idx in leader_pages)
        assert (follower_block.block_id != 0) is (page_idx in follower_pages)
    assert all(not block.is_null for block in restores[4])
    # The worker applies the residency rows (pinning the revived blocks) with
    # the restores that fill them.
    updates = coordinator.take_residency_updates([request.request_id])
    assert len(updates[request.request_id].block_ids) == len(coordinator.device_managers)

    _publish_hisparse_pages(manager)
    state = coordinator.request_states[request.request_id]
    # The leaders stay; the followers outside the active tail, readable from
    # host, are released at once.
    assert state.class_pages("leader").pinned_host_synced_pages == leader_pages
    follower = state.class_pages("follower")
    assert follower.pinned_host_synced_pages | follower.released_pages == follower_pages
    assert follower.released_pages == follower_pages & {0, 1, 2}
    on_device = coordinator.all_pages_on_device_by_class([(request.request_id, num_tokens, 0)])
    assert on_device == {
        "leader": leader_pages == {0, 1, 2, 3},
        "follower": follower_pages == {0, 1, 2, 3},
    }

    manager.free(request)
    assert not coordinator.has_pending_work()
