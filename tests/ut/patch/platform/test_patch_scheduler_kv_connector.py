# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.request import RequestStatus

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.helpers import make_transfer_metadata
from tests.ut.distributed.kv_transfer.kv_p2p.mooncake.test_pull_scheduler import make_pull_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    MooncakeSchedulerSendingThread,
)
from vllm_ascend.patch.platform import patch_scheduler_kv_connector  # noqa: F401


@pytest.mark.parametrize("trigger", ["ack", "lease_expiry"])
def test_zero_token_step_drains_delayed_free_without_worker_output(monkeypatch, trigger: str) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)

    pull_sched = make_pull_scheduler()
    thread = MooncakeSchedulerSendingThread(
        host="127.0.0.1",
        port=6000,
        engine_id="engine-p",
        metadata={0: make_transfer_metadata()},
        tp_size=1,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        use_kv_pp=False,
        ready_event=threading.Event(),
        kv_lease_duration=30,
    )
    pull_sched._sending_thread = thread
    pull_sched._reqs_need_send["req-1"] = time.monotonic()
    thread.add_delayed_request("req-1")
    if trigger == "ack":
        thread._handle_finished_request("req-1")
    else:
        clock.return_value = 31.0

    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    connector.connector_scheduler = pull_sched

    freed: list[str] = []
    fake_sched = SimpleNamespace(
        connector=connector,
        requests={"req-1": SimpleNamespace(request_id="req-1", status=RequestStatus.FINISHED_LENGTH_CAPPED)},
    )

    def original_update_from_output(self, scheduler_output, model_runner_output):
        # Mirrors upstream Scheduler.update_from_output(): skips drain when
        # kv_connector_output is None.
        kv_connector_output = model_runner_output.kv_connector_output
        if kv_connector_output:
            self.connector.update_connector_output(kv_connector_output)
            for req_id in kv_connector_output.finished_sending or ():
                freed.append(req_id)
                self.requests.pop(req_id, None)
        return {}

    monkeypatch.setattr(patch_scheduler_kv_connector, "_original_update_from_output", original_update_from_output)
    assert connector.has_pending_block_frees() is True

    Scheduler.update_from_output(fake_sched, SimpleNamespace(total_num_scheduled_tokens=0), EMPTY_MODEL_RUNNER_OUTPUT)

    assert freed == ["req-1"]
    assert "req-1" not in fake_sched.requests
    assert connector.has_pending_block_frees() is False
    assert EMPTY_MODEL_RUNNER_OUTPUT.kv_connector_output is None


def test_zero_token_step_passthrough_when_no_pending_block_frees(monkeypatch) -> None:
    pull_sched = make_pull_scheduler()
    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    connector.connector_scheduler = pull_sched
    seen_outputs: list[object] = []

    monkeypatch.setattr(
        patch_scheduler_kv_connector,
        "_original_update_from_output",
        lambda self, sched_out, mr_out: (seen_outputs.append(mr_out), {})[1],
    )
    Scheduler.update_from_output(
        SimpleNamespace(connector=connector),
        SimpleNamespace(total_num_scheduled_tokens=0),
        EMPTY_MODEL_RUNNER_OUTPUT,
    )

    assert seen_outputs == [EMPTY_MODEL_RUNNER_OUTPUT]
