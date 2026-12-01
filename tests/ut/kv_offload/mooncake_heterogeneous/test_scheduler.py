# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.scheduler import (
    MooncakeHeterogeneousConnectorScheduler,
)

from .helpers import make_request, make_vllm_config

# Scheduler
# --------------------------------------------------------------------------


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> MooncakeHeterogeneousConnectorScheduler:
    monkeypatch.setattr(MooncakeBaseConnectorScheduler, "__init__", lambda self, *args, **kwargs: None)
    return MooncakeHeterogeneousConnectorScheduler(make_vllm_config(), "engine-p", MagicMock())


def test_prefill_never_matches_external_tokens(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    assert scheduler.get_num_new_matched_tokens(make_request(), 0) == (0, False)


def test_alloc_tracks_only_requests_with_a_transfer_id(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    scheduler.update_state_after_alloc(make_request("tracked", transfer_id="transfer-0"), MagicMock(), 0)
    scheduler.update_state_after_alloc(make_request("untracked"), MagicMock(), 0)

    assert set(scheduler._tracked) == {"tracked"}


def test_alloc_rejects_a_non_string_transfer_id(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    request = make_request("bad", kv_transfer_params={"transfer_id": 17})

    with pytest.raises(ValueError, match="must be a string"):
        scheduler.update_state_after_alloc(request, MagicMock(), 0)


def test_untracked_or_blockless_request_is_released_immediately(
    scheduler: MooncakeHeterogeneousConnectorScheduler,
) -> None:
    # Returning True would delay the free with no completion to release it.
    assert scheduler.request_finished(make_request("unknown"), [[1, 2]]) == (False, None)

    tracked = make_request("tracked", transfer_id="transfer-0")
    scheduler.update_state_after_alloc(tracked, MagicMock(), 0)
    assert scheduler.request_finished(tracked, [[]]) == (False, None)
    assert scheduler._tracked == {}


def test_tracked_request_delays_its_release(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    request = make_request("tracked", transfer_id="transfer-0")
    scheduler.update_state_after_alloc(request, MagicMock(), 0)

    assert scheduler.request_finished(request, [[3, 4]]) == (True, None)
    assert scheduler._tracked["tracked"].local_block_ids == (3, 4)


def test_ungrouped_block_ids_are_accepted_defensively(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    request = make_request("tracked", transfer_id="transfer-0")
    scheduler.update_state_after_alloc(request, MagicMock(), 0)

    assert scheduler.request_finished(request, [3, 4]) == (True, None)
    assert scheduler._tracked["tracked"].local_block_ids == (3, 4)


def test_build_meta_emits_only_ready_requests_and_only_once(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    ready = make_request("ready", transfer_id="transfer-ready")
    pending = make_request("pending", transfer_id="transfer-pending")
    scheduler.update_state_after_alloc(ready, MagicMock(), 0)
    scheduler.update_state_after_alloc(pending, MagicMock(), 0)
    scheduler.request_finished(ready, [[3, 4]])

    metadata = scheduler.build_connector_meta(MagicMock())

    assert set(metadata.send_requests) == {"ready"}
    assert metadata.send_requests["ready"].local_block_ids == (3, 4)
    # Re-emitting would push the same KV twice.
    assert scheduler.build_connector_meta(MagicMock()).send_requests == {}
    assert set(scheduler._tracked) == {"pending"}


def test_scheduler_no_op_hooks_are_safe(scheduler: MooncakeHeterogeneousConnectorScheduler) -> None:
    scheduler.shutdown()
    scheduler.update_connector_output(MagicMock())
    scheduler.set_xfer_handshake_metadata_from_workers({})
