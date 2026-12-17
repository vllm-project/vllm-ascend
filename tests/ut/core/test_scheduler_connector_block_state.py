# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler, make_dyntra_test_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.ascend_config import clear_ascend_config
from vllm_ascend.core.dyntra_lb_scheduler import AsyncDyntraLBScheduler, DyntraLBScheduler
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.recompute_scheduler import (
    AsyncDyntraLBRecomputeScheduler,
    AsyncRecomputeScheduler,
    DyntraLBRecomputeScheduler,
    RecomputeScheduler,
)
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceScheduler
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize("scheduler_cls", [DyntraLBScheduler, RecomputeScheduler, BalanceScheduler])
@pytest.mark.parametrize("chunk_budget", [16, 64])
def test_async_kv_load_transfers_parked_reservation(monkeypatch, scheduler_cls, chunk_budget):
    block_size = 16
    config = make_dyntra_test_config(block_size=block_size)
    config.kv_transfer_config = None
    scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=scheduler_cls)
    if isinstance(scheduler, BalanceScheduler):
        scheduler._balance_enabled = True
        scheduler.balance_queue = [torch.tensor([0], dtype=torch.int)]
    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.get_num_new_matched_tokens.return_value = (block_size, True)
    scheduler.connector = connector
    request = create_request(1, num_tokens=4 * block_size, block_size=block_size)
    scheduler.add_request(request)

    # A second scheduling pass before the transfer finishes must preserve the reservation and transfer flag.
    for _ in range(2):
        pending_out = scheduler.schedule()
        assert request.request_id not in pending_out.num_scheduled_tokens
        assert pending_out.has_pending_kv_transfers is True
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        remaining = scheduler._request_remaining_blocks(request)
        assert remaining > 0
        assert scheduler._parked_reservations == {request: remaining}
        assert request not in scheduler._inflight_prefills
        assert scheduler._inflight_prefill_reserved_blocks() == remaining

    scheduler.update_from_output(pending_out, create_model_runner_output([], finished_recving={request.request_id}))
    scheduler.max_num_scheduled_tokens = chunk_budget
    update_after_schedule = scheduler._update_after_schedule

    def check_admission(output):
        assert request in scheduler.running
        assert request not in scheduler._parked_reservations
        assert scheduler._parked_reserved_blocks == 0
        assert request in scheduler._inflight_prefills
        assert scheduler._inflight_prefill_reserved_blocks() == scheduler._request_remaining_blocks(request)
        update_after_schedule(output)

    monkeypatch.setattr(scheduler, "_update_after_schedule", check_admission)
    output = scheduler.schedule()
    assert output.has_pending_kv_transfers is False
    remaining_tokens = request.num_tokens - block_size
    assert output.num_scheduled_tokens[request.request_id] == min(chunk_budget, remaining_tokens)
    assert (request in scheduler._inflight_prefills) == (chunk_budget < remaining_tokens)


@pytest.mark.parametrize(
    "scheduler_cls",
    [DyntraLBScheduler, AsyncDyntraLBScheduler, BalanceScheduler],
)
@pytest.mark.parametrize("with_connector", [False, True])
def test_boundary_state_is_drained_consumed_and_not_dispatched(monkeypatch, scheduler_cls, with_connector):
    """Hand off main snapshots locally; preserve release connector metadata."""
    scheduler = create_dyntra_lb_scheduler(make_dyntra_test_config(), scheduler_cls=scheduler_cls)
    if isinstance(scheduler, BalanceScheduler):
        # Exercise the local schedule implementation, not its super fallback.
        scheduler._balance_enabled = True
        scheduler.balance_queue = [torch.tensor([0], dtype=torch.int)]

    scheduler.connector = object() if with_connector else None
    scheduler.ec_connector = None
    scheduler.requests = {"cached": object(), "boundary": object()}
    cached_data = SimpleNamespace(req_ids=["cached", "unchanged"], new_block_ids=[([9],), None])
    monkeypatch.setattr(scheduler, "_make_cached_request_data", lambda *args, **kwargs: cached_data)
    offers = {"boundary": [(0, 42, 128)], "finished": [(0, 43, 128)]}
    drain = Mock(side_effect=[offers, {}])
    get_blocks = Mock(side_effect=lambda req_id: {"cached": ([1, 9],), "boundary": ([42],)}[req_id])
    monkeypatch.setattr(scheduler.kv_cache_manager, "take_boundary_state_offloads", drain)
    monkeypatch.setattr(scheduler.kv_cache_manager, "get_block_ids", get_blocks)
    seen_states: list[Any] = []
    metadata = object()

    def build_metadata(connector, output):
        assert connector is scheduler.connector
        seen_states.append(output.kv_connector_block_state)
        return metadata

    def update_after_schedule(output):
        assert output.kv_connector_block_state is None

    monkeypatch.setattr(scheduler, "_build_kv_connector_meta", build_metadata)
    monkeypatch.setattr(scheduler, "_update_after_schedule", update_after_schedule)

    first_output = scheduler.schedule()
    second_output = scheduler.schedule()
    assert drain.call_count == 2
    assert first_output.kv_connector_block_state is None
    assert second_output.kv_connector_block_state is None
    if with_connector:
        assert first_output.kv_connector_metadata is metadata
        assert second_output.kv_connector_metadata is metadata
        get_blocks.assert_not_called()
        assert seen_states[0].req_ids == {"boundary"}
        assert seen_states[0].get_block_ids("boundary") == ([42],)
        assert seen_states[0].get_block_ids("cached") is None
        assert seen_states[0].get_block_ids("finished") is None
        assert seen_states[1].req_ids == set()
        get_blocks.assert_called_once_with("boundary")
        assert seen_states[0].boundary_state_offloads is offers
        assert seen_states[1].boundary_state_offloads == {}
    else:
        assert seen_states == []
        get_blocks.assert_not_called()


@pytest.mark.parametrize(
    "scheduler_cls",
    [
        DyntraLBScheduler,
        AsyncDyntraLBScheduler,
        RecomputeScheduler,
        AsyncRecomputeScheduler,
        DyntraLBRecomputeScheduler,
        AsyncDyntraLBRecomputeScheduler,
    ],
)
@pytest.mark.parametrize("loaded_groups", [(), (0,), (0, 1)])
@pytest.mark.parametrize("async_load", [False, True])
def test_kv_zeroing_preserves_only_async_loaded_groups(scheduler_cls, loaded_groups, async_load):
    """Keep transferred pages intact without skipping other groups or local allocations."""
    block_size = 16
    num_blocks = 100
    config = make_dyntra_test_config(block_size=block_size)
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = issubclass(scheduler_cls, AsyncScheduler)
    config.cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                [f"layer-{index}"],
                FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=dtype),
            )
            for index, dtype in enumerate([torch.float16, torch.float32])
        ],
    )
    if not vllm_version_is("0.35.0"):
        kv_cache_config.needs_kv_cache_zeroing = kv_cache_config.has_mixed_precision_kv_cache
    scheduler = scheduler_cls(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        structured_output_manager=StructuredOutputManager(config),
    )
    assert scheduler.needs_kv_cache_zeroing
    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.get_num_new_matched_tokens.return_value = (2 * block_size, async_load)
    if vllm_version_is("0.35.0"):
        connector.get_loaded_kv_cache_group_ids.return_value = loaded_groups
    else:
        connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = loaded_groups
    scheduler.connector = connector
    request = create_request(1, num_tokens=4 * block_size, block_size=block_size)
    scheduler.add_request(request)

    output = scheduler.schedule()

    blocks = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert all(blocks)
    expected_zeroed = {
        block_id
        for index, group_blocks in enumerate(blocks)
        for block_id in group_blocks
        if not async_load or index not in loaded_groups
    }
    assert set(output.new_block_ids_to_zero or []) == expected_zeroed
    if async_load:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert request in scheduler.kv_holding_waiting
        assert request.request_id not in output.num_scheduled_tokens
        if vllm_version_is("0.35.0"):
            connector.get_loaded_kv_cache_group_ids.assert_called_once_with(request)
        else:
            connector.get_loaded_kv_cache_group_ids_for_prefix.assert_called_once_with(request, 2 * block_size)
    else:
        assert request.request_id in output.num_scheduled_tokens
        connector.get_loaded_kv_cache_group_ids.assert_not_called()
        if not vllm_version_is("0.35.0"):
            connector.get_loaded_kv_cache_group_ids_for_prefix.assert_not_called()

    # A later local allocation must still be zeroed, even for a transferred group.
    connector.get_num_new_matched_tokens.return_value = (0, False)
    local_request = create_request(2, num_tokens=block_size, block_size=block_size)
    scheduler.add_request(local_request)
    local_output = scheduler.schedule()
    local_blocks = scheduler.kv_cache_manager.get_block_ids(local_request.request_id)
    assert local_request.request_id in local_output.num_scheduled_tokens
    local_block_ids = {block_id for group_blocks in local_blocks for block_id in group_blocks}
    local_zeroed = set(local_output.new_block_ids_to_zero or [])
    assert local_block_ids <= local_zeroed
    assert local_zeroed.isdisjoint(block_id for group_blocks in blocks for block_id in group_blocks)


def _make_copied_scheduler(
    cls: type[Any],
    *,
    max_seqs: int = 3,
    per_step: int | None = None,
    inflight: int | None = None,
    with_connector: bool = True,
    spec_tokens: int | None = None,
    dp_size: int | None = None,
) -> Any:
    clear_ascend_config()
    base: dict[str, Any] = {"max_num_seqs": max_seqs, "max_num_batched_tokens": 512, "block_size": 16}
    if spec_tokens is not None or dp_size is not None:
        if spec_tokens is not None:
            base.update(speculative_method="mtp", num_speculative_tokens=spec_tokens)
        cfg = create_vllm_config(**base)
    else:
        cfg = make_dyntra_test_config(**base)
    if not with_connector:
        cfg.kv_transfer_config = None
    if dp_size is not None:
        cfg.parallel_config.data_parallel_size = dp_size
    cfg.scheduler_config.max_async_kv_loads_per_step = per_step
    cfg.scheduler_config.max_num_inflight_kv_loads = inflight
    if cls is BalanceScheduler:
        cfg.additional_config = {"scheduler_config": {"enable_balance_scheduling": True}}
    s: Any = create_dyntra_lb_scheduler(cfg, scheduler_cls=cls, num_blocks=64)
    if cls is BalanceScheduler:
        s._balance_enabled = True
        s.balance_queue = [torch.tensor(0), torch.tensor(0)]
    return s


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
@pytest.mark.parametrize(("per_step", "inflight"), [(1, None), (None, 2), (1, 2)])
def test_async_kv_load_caps_across_copied_schedulers(scheduler_cls, per_step, inflight):
    s = _make_copied_scheduler(scheduler_cls, per_step=per_step, inflight=inflight)
    remotes = [create_request(i + 1, num_tokens=36, block_size=16, do_remote_prefill=True) for i in range(3)]
    local = create_request(10, num_tokens=16, block_size=16)
    for req in (*remotes, local):
        s.add_request(req)
    assert list(s.async_kv_waiting) == remotes and list(s.waiting) == [local]

    n1 = 1 if per_step == 1 else 2
    out1 = s.schedule()
    assert out1.num_scheduled_tokens == {local.request_id: 16}
    assert list(s.kv_holding_waiting) == remotes[:n1] and list(s.async_kv_waiting) == remotes[n1:]
    assert s._inflight_prefill_reserved_blocks() == sum(s._request_remaining_blocks(r) for r in remotes[:n1])

    s.update_from_output(out1, create_model_runner_output([local]))
    out2 = s.schedule()
    assert list(s.kv_holding_waiting) == remotes[:2] and list(s.async_kv_waiting) == [remotes[2]]

    s.update_from_output(
        out2,
        create_model_runner_output(
            [local], finished_recving={remotes[0].request_id, remotes[1].request_id}, use_eos=True
        ),
    )
    out3 = s.schedule()
    assert set(s.running) == {remotes[0], remotes[1]} and remotes[2].status == RequestStatus.WAITING_FOR_REMOTE_KVS

    s.update_from_output(
        out3, create_model_runner_output(remotes[:2], finished_recving={remotes[2].request_id}, use_eos=True)
    )
    out4 = s.schedule()
    assert s.running == [remotes[2]]
    s.update_from_output(out4, create_model_runner_output([remotes[2]], use_eos=True))
    s.schedule()
    assert_scheduler_empty(s)
    assert (len(s.kv_holding_waiting), len(s.async_kv_waiting), s._inflight_prefill_reserved_blocks()) == (0, 0, 0)


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_copied_schedulers_spec_padding_and_can_skip_drafts(scheduler_cls):
    s = _make_copied_scheduler(scheduler_cls, with_connector=False, spec_tokens=2, dp_size=2)
    assert s.can_skip_drafts is True
    fresh = create_request(1, num_tokens=1, max_tokens=1, block_size=16)
    s.add_request(fresh)
    out = s.schedule()
    assert out.num_scheduled_tokens[fresh.request_id] == 1 and out.skip_drafts is True
    assert fresh.request_id not in out.scheduled_spec_decode_tokens

    # The threshold caps a competing prefill but must leave the padded decode step intact.
    s2 = _make_copied_scheduler(scheduler_cls, with_connector=False, spec_tokens=3)
    s2.scheduler_config.enable_chunked_prefill = True
    s2.scheduler_config.long_prefill_token_threshold = 2
    resumed = create_request(2, num_tokens=17, block_size=16)
    prefill = create_request(3, num_tokens=8, block_size=16)
    conn = MagicMock(spec=KVConnectorBase_V1)
    conn.get_num_new_matched_tokens.side_effect = lambda r, _: (16 if r is resumed else 0, False)
    conn.request_finished.return_value = (False, None)
    s2.connector = conn
    s2.add_request(resumed)
    s2.add_request(prefill)
    out2 = s2.schedule()
    assert out2.num_scheduled_tokens == {resumed.request_id: 4, prefill.request_id: 2}
    assert out2.scheduled_spec_decode_tokens == {resumed.request_id: [-1, -1, -1]}


@pytest.mark.parametrize("scheduler_cls", [BalanceScheduler, DyntraLBScheduler, RecomputeScheduler])
def test_copied_schedulers_versioned_replay_and_main_sync_behaviors(scheduler_cls, monkeypatch):
    # Dual-baseline: real prefix_replay_tokens exercises versioned replay/group-id signatures.
    s_rep = _make_copied_scheduler(scheduler_cls)
    s_rep.prefix_replay_tokens = 16
    monkeypatch.setattr(s_rep.connector, "get_num_new_matched_tokens", lambda r, _: (32, True))
    req_rep = create_request(1, num_tokens=48, block_size=16, do_remote_prefill=True)
    s_rep.add_request(req_rep)
    s_rep.schedule()
    assert req_rep.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    if vllm_version_is("0.35.0"):
        return

    # Main-only: prefill_kv_stopped updates without prefill_hold and defers_hit skips cleanly.
    s = _make_copied_scheduler(scheduler_cls, with_connector=False)
    r1, r2 = create_request(1, num_tokens=32, block_size=16), create_request(2, num_tokens=32, block_size=16)
    s.add_request(r1)
    monkeypatch.setattr(s.kv_cache_manager, "allocate_slots", lambda *a, **kw: None)
    s.schedule()
    assert s.prefill_hold is None and s.prefill_kv_stopped is True
    monkeypatch.undo()

    s.add_request(r2)
    orig, deferred = s._get_local_prefix_cache_hit, s.kv_cache_manager.empty_kv_cache_blocks
    monkeypatch.setattr(
        s, "_get_local_prefix_cache_hit", lambda r, m=None: (deferred, 16, 0, False) if r is r1 else orig(r, m)
    )
    monkeypatch.setattr(s.kv_cache_manager, "defers_hit", lambda blocks: blocks is deferred)
    out = s.schedule()
    assert r1.request_id not in out.num_scheduled_tokens and r2.request_id in out.num_scheduled_tokens
    assert s.prefill_kv_stopped is False

    # Main-only: prompt_embeds slicing respects recompute_kv_load_failures.
    embeds = torch.arange(17 * 4, dtype=torch.float32).reshape(17, 4)
    for recompute_failures, expected_offset, expected_rows in ((False, 16, 1), (True, 0, 17)):
        s2 = _make_copied_scheduler(scheduler_cls)
        s2.recompute_kv_load_failures = recompute_failures
        monkeypatch.setattr(s2.connector, "get_num_new_matched_tokens", lambda r, _: (16, False))
        req = create_request(9, num_tokens=17, block_size=16)
        req.prompt_embeds = embeds.clone()
        s2.add_request(req)
        new_req = s2.schedule().scheduled_new_reqs[0]
        assert new_req.prompt_embeds_offset == expected_offset and new_req.prompt_embeds is not None
        assert new_req.prompt_embeds.shape == (expected_rows, 4)
        assert torch.equal(new_req.prompt_embeds, embeds[expected_offset:])
