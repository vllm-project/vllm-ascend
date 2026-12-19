# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import json
import queue
import threading
from types import SimpleNamespace

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_receipts import PullReadTracker, PullReceipts


def test_callback_and_worker_output_must_both_drain():
    receiver = SimpleNamespace(
        request_queue=queue.Queue(),
        finished_requests=queue.SimpleQueue(),
        invalid_block_ids=set(),
        invalid_block_ids_lock=threading.Lock(),
        is_alive=lambda: True,
    )
    tracker = PullReadTracker(1)
    tracker.snapshot(receiver, "arm", "decode")
    tracker.enqueue(["decode"])
    receiver.request_queue.put("decode")
    receiver.request_queue.get()
    receiver.request_queue.task_done()
    status = tracker.snapshot(receiver, "status", None)
    assert status["pending_reads"] == 1 and status["unfinished_tasks"] == 0
    with pytest.raises(RuntimeError, match="settled"):
        tracker.snapshot(receiver, "finish", "decode")
    request = SimpleNamespace(remote_engine_id="engine", remote_request_id="p", remote_block_ids=[[1]])
    tracker.finish("decode", request, False, receiver.finished_requests)
    with pytest.raises(RuntimeError, match="settled"):
        tracker.snapshot(receiver, "finish", "decode")
    assert receiver.finished_requests.get() == ("decode", False)
    with pytest.raises(ValueError, match="transition"):
        tracker.snapshot(receiver, "finish", "stale")
    (witness,) = tracker.snapshot(receiver, "finish", "decode")["kv_handoff_witness"]
    assert witness["bytes_transferred"] == 0
    tracker.enqueue(["bad"])
    tracker.finish("bad", request, True, receiver.finished_requests)
    with pytest.raises(RuntimeError, match="failed"):
        tracker.snapshot(receiver, "status", None)


@pytest.mark.parametrize("producer", [True, False])
def test_scheduler_receipt_requires_actual_release(tmp_path, producer):
    tmp_path.chmod(0o700)
    writer = PullReceipts(str(tmp_path))
    thread = SimpleNamespace(
        is_alive=lambda: True,
        state_lock=threading.Lock(),
        finished_requests=queue.SimpleQueue(),
        delayed_free_requests={},
        renewed_requests={},
        lease_expired=False,
        notification_failed=False,
        request_queue=queue.Queue(),
        requests={},
        sending=False,
    )
    scheduler = SimpleNamespace(
        _reqs_need_send={},
        _reqs_need_recv={},
        _reqs_in_batch=set(),
        _reqs_recv_info={},
        _sending_thread=thread,
        _recving_thread=thread,
        _heartbeat_thread=thread,
        engine_id="engine",
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=producer, kv_role="kv_producer" if producer else "kv_consumer"
        ),
    )
    manager = SimpleNamespace(
        block_pool=SimpleNamespace(num_gpu_blocks=10, get_num_free_blocks=lambda: 9),
        get_block_ids=lambda key: ([1],),
    )
    writer.record("req", completed=True)
    assert not writer.publish(scheduler, None)
    assert not writer.publish(scheduler, manager)
    manager.get_block_ids = lambda key: ([],)
    manager.block_pool.get_num_free_blocks = lambda: 8
    assert not writer.publish(scheduler, manager)
    manager.block_pool.get_num_free_blocks = lambda: 9
    if producer:
        thread.finished_requests.put("req")
        assert not writer.publish(scheduler, manager)
        thread.finished_requests.get()
    else:
        thread.sending = True
        assert not writer.publish(scheduler, manager)
        thread.sending = False
    assert writer.publish(scheduler, manager)
    proof = json.loads((tmp_path / "pull.json").read_text())
    assert proof["clean"] and proof["sequence"] == 5
    assert proof["requests"] == {"req": {"completed": True}}
    detached = writer.snapshot(scheduler, manager)
    detached["requests"]["req"]["completed"] = False
    assert writer.snapshot(scheduler, manager)["requests"] == proof["requests"]
    manager.block_pool.get_num_free_blocks = lambda: 10
    assert not writer.publish(scheduler, manager)
    assert writer.snapshot(scheduler, manager)["failure"] == "invalid_block_pool"
    manager.block_pool.get_num_free_blocks = lambda: 9
    thread.lease_expired = thread.notification_failed = True
    assert not writer.publish(scheduler, manager)
    assert json.loads((tmp_path / "pull.json").read_text())["failure"] == (
        "expired" if producer else "notification_failed"
    )


def test_private_bounded_non_replayable_receipts(tmp_path):
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        PullReceipts(str(tmp_path))
    tmp_path.chmod(0o700)
    for key, failure in [("x" * 257, "overflow"), ("duplicate", "duplicate")]:
        writer = PullReceipts(str(tmp_path))
        writer.record(key, completed=True)
        writer.record(key, completed=True)
        assert writer.failure == failure


def test_positive_allocation_and_successful_receive_are_both_required(tmp_path):
    tmp_path.chmod(0o700)
    writer = PullReceipts(str(tmp_path))
    writer.record("d", external_tokens=16)
    assert not writer.received("d")
    writer.record("d", failed=False)
    assert writer.received("d")
    writer.record("recompute", failed=False, external_tokens=0)
    writer.record("failed", failed=True, external_tokens=16)
    assert not writer.received("recompute")
    assert not writer.received("failed")
