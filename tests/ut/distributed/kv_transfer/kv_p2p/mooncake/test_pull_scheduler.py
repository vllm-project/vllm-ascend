# SPDX-License-Identifier: Apache-2.0

import logging
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import msgspec
import pytest
import torch
import zmq
from cachetools import TTLCache
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import heartbeat as heartbeat_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat import (
    HEARTBEAT_MSG,
    MooncakeHeartbeatThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    ACK_MSG,
    DELAYED_FREE_STATUS_INTERVAL_SECONDS,
    DONE_RECVING_MSG,
    MooncakePullConnectorScheduler,
    MooncakeSchedulerRecvingThread,
    MooncakeSchedulerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import truncate_request_for_prefill

from .helpers import (
    make_attention_spec,
    make_blocks,
    make_circular_spec,
    make_full_spec,
    make_group,
    make_mamba_spec,
    make_request,
    make_transfer_metadata,
)


def make_sending_thread(
    metadata: dict[int | tuple[int, ...], object] | None = None,
    *,
    tp_size: int = 1,
    pp_size: int = 1,
    pcp_size: int = 1,
    dcp_size: int = 1,
    use_kv_pp: bool = False,
) -> MooncakeSchedulerSendingThread:
    return MooncakeSchedulerSendingThread(
        host="127.0.0.1",
        port=6000,
        engine_id="engine-p",
        metadata=metadata or {0: make_transfer_metadata()},  # type: ignore[arg-type]
        tp_size=tp_size,
        pp_size=pp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        use_kv_pp=use_kv_pp,
        ready_event=threading.Event(),
        kv_lease_duration=30,  # Explicit short lease for boundary tests.
    )


def test_tp1_nhd_handshake_preserves_kvpp_layer_union():
    workers: dict[int | tuple[int, ...], Any] = {}
    for rank, name in enumerate(("attention.a", "attention.b")):
        metadata = make_transfer_metadata(
            layer_names=[name],
            block_shapes=[[(16, 2, 4)]],
            block_lens=[[256]],
            block_strides=[[256]],
        )
        workers[(0, rank, 0)] = replace(metadata, nhd_layers=(name,))
    thread = make_sending_thread(workers, pcp_size=len(workers), use_kv_pp=True)
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    pp = decoded.metadata_by_pp_rank[0]
    assert pp.nhd_layers == tuple(pp.layer_names) == ("attention.a", "attention.b")
    with pytest.raises(ValueError, match="nhd_layers"):
        make_sending_thread(
            {(0, 0, 0): workers[(0, 0, 0)], (0, 1, 0): replace(workers[(0, 0, 0)], nhd_layers=())},
            pcp_size=len(workers),
        )


def make_pull_scheduler(*, scheduler_cls=MooncakePullConnectorScheduler) -> MooncakePullConnectorScheduler:
    scheduler = scheduler_cls.__new__(scheduler_cls)
    scheduler.need_truncate = False
    scheduler._logged_mamba_allocation = False
    scheduler.num_speculative_tokens = 0
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    scheduler.kv_cache_groups = [make_group(make_full_spec())]
    scheduler.engine_id = "engine-p"
    scheduler.side_channel_host = "10.0.0.10"
    scheduler.side_channel_port = 6000
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_send = {}
    scheduler._reqs_in_batch = set()
    scheduler._reqs_recv_info = {}
    scheduler._validated_producer_leases = TTLCache(
        maxsize=pull_scheduler.PRODUCER_LEASE_CACHE_MAX_SIZE,
        ttl=pull_scheduler.PRODUCER_LEASE_CACHE_TTL_SECONDS,
        timer=time.monotonic,
    )
    scheduler._sending_thread = None
    scheduler._recving_thread = None
    scheduler._heartbeat_thread = None
    scheduler._kv_lease_duration = 30
    return scheduler


def test_sending_thread_merges_tp_private_and_pp_common_metadata() -> None:
    first = make_transfer_metadata(te_rpc_port=9000, local_ip="10.0.0.1", base_addrs=[[1000]])
    second = make_transfer_metadata(te_rpc_port=9001, local_ip="10.0.0.2", base_addrs=[[2000]])

    thread = make_sending_thread({0: first, 1: second}, tp_size=2)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    assert decoded.use_kv_pp is False
    pp_metadata = decoded.metadata_by_pp_rank[0]
    assert pp_metadata.layer_names == first.layer_names
    assert pp_metadata.block_shapes == first.block_shapes
    assert pp_metadata.dcp_sharded == first.dcp_sharded
    tp_metadata = pp_metadata.metadata_by_pcp_rank[0].metadata_by_tp_rank
    assert tp_metadata[0].kv_caches_base_addr == [[1000]]
    assert tp_metadata[1].kv_caches_base_addr == [[2000]]
    assert tp_metadata[1].te_rpc_port == 9001


def test_sending_thread_merges_layer_split_metadata_by_name() -> None:
    tp0 = make_transfer_metadata(
        layer_names=["layer.0", "layer.2"],
        group_indices=[0, 0],
        base_addrs=[[1000], [3000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_size_scales=[[1], [1]],
    )
    tp1 = make_transfer_metadata(
        te_rpc_port=9001,
        local_ip="10.0.0.2",
        layer_names=["layer.1", "layer.2"],
        group_indices=[0, 0],
        base_addrs=[[2000], [4000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_size_scales=[[1], [1]],
    )

    thread = make_sending_thread({0: tp0, 1: tp1}, tp_size=2, use_kv_pp=True)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    assert decoded.use_kv_pp is True
    pp_metadata = decoded.metadata_by_pp_rank[0]
    assert pp_metadata.layer_names == ["layer.0", "layer.1", "layer.2"]
    assert pp_metadata.layer_block_sizes == [16, 16, 16]
    tp_metadata = pp_metadata.metadata_by_pcp_rank[0].metadata_by_tp_rank
    assert tp_metadata[0].layer_indices == [0, 2]
    assert tp_metadata[0].kv_caches_base_addr == [[1000], [], [3000]]
    assert tp_metadata[1].layer_indices == [1, 2]
    assert tp_metadata[1].kv_caches_base_addr == [[], [2000], [4000]]


def test_sending_thread_rejects_layer_split_with_dcp() -> None:
    tp0 = make_transfer_metadata(layer_names=["layer.0"], base_addrs=[[1000]])
    tp1 = make_transfer_metadata(
        te_rpc_port=9001,
        local_ip="10.0.0.2",
        layer_names=["layer.1"],
        base_addrs=[[2000]],
    )

    with pytest.raises(ValueError, match="KVPP cannot be combined with DCP"):
        make_sending_thread({0: tp0, 1: tp1}, tp_size=2, dcp_size=2, use_kv_pp=True)


def test_sending_thread_aligns_different_tp_layer_orders() -> None:
    tp0 = make_transfer_metadata(
        layer_names=["layer.0", "layer.1"],
        group_indices=[0, 0],
        base_addrs=[[1000], [2000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_size_scales=[[1], [1]],
    )
    tp1 = make_transfer_metadata(
        te_rpc_port=9001,
        local_ip="10.0.0.2",
        layer_names=["layer.1", "layer.0"],
        group_indices=[0, 0],
        base_addrs=[[4000], [3000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_size_scales=[[1], [1]],
    )

    thread = make_sending_thread({0: tp0, 1: tp1}, tp_size=2)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    pp_metadata = decoded.metadata_by_pp_rank[0]
    assert pp_metadata.layer_names == ["layer.0", "layer.1"]
    tp_metadata = pp_metadata.metadata_by_pcp_rank[0].metadata_by_tp_rank
    assert tp_metadata[0].layer_indices == [0, 1]
    assert tp_metadata[1].layer_indices == [0, 1]
    assert tp_metadata[1].kv_caches_base_addr == [
        [3000],
        [4000],
    ]


def test_sending_thread_accepts_pp_aware_keys() -> None:
    pp0 = make_transfer_metadata(layer_names=["pp0.layer"])
    pp1 = make_transfer_metadata(layer_names=["pp1.layer"], base_addrs=[[3000]])

    thread = make_sending_thread({(0, 0): pp0, (1, 0): pp1}, pp_size=2)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    assert decoded.metadata_by_pp_rank[0].layer_names == ["pp0.layer"]
    assert decoded.metadata_by_pp_rank[1].layer_names == ["pp1.layer"]


def test_sending_thread_groups_kvpp_layers_across_all_pcp_tp_workers() -> None:
    metadata: dict[int | tuple[int, ...], object] = {}
    for pcp_rank, tp_rank, kvpp_rank in ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)):
        metadata[(0, pcp_rank, tp_rank)] = make_transfer_metadata(
            te_rpc_port=9000 + kvpp_rank,
            local_ip=f"10.0.{pcp_rank}.{tp_rank + 1}",
            layer_names=[f"layer.{kvpp_rank}", "mtp.layer"],
            base_addrs=[[1000 + kvpp_rank * 1000], [9000 + kvpp_rank * 100]],
            handshake_port=5000 + kvpp_rank,
        )

    thread = make_sending_thread(metadata, tp_size=2, pcp_size=2, use_kv_pp=True)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    pp_metadata = decoded.metadata_by_pp_rank[0]
    assert decoded.use_kv_pp
    assert pp_metadata.layer_names == ["layer.0", "layer.1", "layer.2", "layer.3", "mtp.layer"]
    assert set(pp_metadata.metadata_by_pcp_rank) == {0, 1}
    for pcp_rank, tp_rank, kvpp_rank in ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)):
        worker_metadata = pp_metadata.metadata_by_pcp_rank[pcp_rank].metadata_by_tp_rank[tp_rank]
        assert worker_metadata.layer_indices == [kvpp_rank, 4]
        assert worker_metadata.kv_caches_base_addr[kvpp_rank] == [1000 + kvpp_rank * 1000]
        assert worker_metadata.kv_caches_base_addr[4] == [9000 + kvpp_rank * 100]


def test_sending_thread_uses_configured_kvpp_when_worker_layers_match() -> None:
    metadata: dict[int | tuple[int, ...], object] = {
        (0, pcp_rank, tp_rank): make_transfer_metadata(
            te_rpc_port=9000 + pcp_rank * 2 + tp_rank,
            base_addrs=[[1000 + pcp_rank * 2000 + tp_rank * 1000]],
        )
        for pcp_rank in range(2)
        for tp_rank in range(2)
    }

    thread = make_sending_thread(metadata, tp_size=2, pcp_size=2, use_kv_pp=True)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )

    assert decoded.use_kv_pp


def test_shared_host_only_rank_zero_publishes_main():
    common = dict(hisparse_host_layers=("main",), hisparse_shared_host=True)
    rank0 = replace(make_transfer_metadata(layer_names=["index", "main"], base_addrs=[[10], [20]]), **common)
    rank1 = replace(make_transfer_metadata(layer_names=["index"], base_addrs=[[30]]), **common)
    thread = make_sending_thread({0: rank0, 1: rank1}, tp_size=2)
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    pp = decoded.metadata_by_pp_rank[0]
    assert pp.hisparse_host_layers == ("main",)
    ranks = pp.metadata_by_pcp_rank[0].metadata_by_tp_rank
    assert ranks[0].kv_caches_base_addr == [[10], [20]]
    assert ranks[1].kv_caches_base_addr == [[30], []]


def test_sending_thread_rejects_layer_split_when_kvpp_is_disabled() -> None:
    tp0 = make_transfer_metadata(layer_names=["layer.0"])
    tp1 = make_transfer_metadata(layer_names=["layer.1"], te_rpc_port=9001)

    with pytest.raises(ValueError, match="different KV-cache layers while KVPP is disabled"):
        make_sending_thread({0: tp0, 1: tp1}, tp_size=2)


def test_sending_thread_rejects_incomplete_or_inconsistent_workers() -> None:
    metadata = make_transfer_metadata()
    with pytest.raises(ValueError, match="incomplete PCP ranks"):
        make_sending_thread({(0, 0, 0): metadata}, pcp_size=2)

    with pytest.raises(ValueError, match="incomplete TP ranks"):
        make_sending_thread({0: metadata}, tp_size=2)

    mismatched_layout = replace(metadata, dcp_sharded=[False], te_rpc_port=9001)
    with pytest.raises(ValueError, match="mismatch in.*dcp_sharded"):
        make_sending_thread({0: metadata, 1: mismatched_layout}, tp_size=2)

    mismatched = replace(metadata, block_lens=[[256]], te_rpc_port=9001)
    with pytest.raises(ValueError, match="mismatch in.*block_lens"):
        make_sending_thread({0: metadata, 1: mismatched}, tp_size=2)


def test_sending_thread_handles_completion_once() -> None:
    thread = make_sending_thread()

    thread.add_delayed_request("normal")
    thread._handle_finished_request("normal")
    thread._handle_finished_request("normal")
    assert thread.get_and_clear_finished_requests() == {"normal"}
    assert not thread.delayed_free_requests

    thread._handle_finished_request("normal")
    assert thread.get_and_clear_finished_requests() == set()


def test_sending_thread_ignores_unknown_completion() -> None:
    thread = make_sending_thread()

    thread._handle_finished_request("unknown")
    assert thread.get_and_clear_finished_requests() == set()
    thread.add_delayed_request("unknown")
    assert thread.get_and_clear_finished_requests() == set()
    thread._handle_finished_request("unknown")
    assert thread.get_and_clear_finished_requests() == {"unknown"}


def test_sending_thread_acks_duplicate_and_unknown_completion() -> None:
    thread = make_sending_thread()
    thread.add_delayed_request("normal")
    sock = MagicMock()
    sock.recv_multipart.side_effect = [
        [b"consumer", b"", msgspec.msgpack.encode((DONE_RECVING_MSG, request_id))]
        for request_id in ("normal", "normal", "unknown")
    ] + [KeyboardInterrupt()]

    with pytest.raises(KeyboardInterrupt):
        thread._run_busy_loop(sock)

    assert sock.send_multipart.call_args_list == [call((b"consumer", b"", ACK_MSG))] * 3
    assert thread.get_and_clear_finished_requests() == {"normal"}


def test_sending_thread_does_not_retain_completed_request_ids() -> None:
    thread = make_sending_thread()

    for index in range(100):
        request_id = f"request-{index}"
        thread.add_delayed_request(request_id)
        thread._handle_finished_request(request_id)
        assert thread.get_and_clear_finished_requests() == {request_id}
        thread._handle_finished_request(request_id)

    assert thread.get_and_clear_finished_requests() == set()
    assert not thread.delayed_free_requests
    assert thread.finished_requests.empty()
    assert not getattr(thread, "finished_request_ids", set())
    assert not getattr(thread, "early_finished_requests", set())


def test_sending_thread_force_frees_expired_request(monkeypatch: pytest.MonkeyPatch) -> None:
    thread = make_sending_thread()
    clock = MagicMock(return_value=10.0)
    monkeypatch.setattr(
        pull_scheduler.time,
        "monotonic",
        clock,
    )
    thread.add_delayed_request("expired")
    clock.return_value = 40.0

    assert thread.get_and_clear_finished_requests() == {"expired"}
    assert not thread.delayed_free_requests

    thread._handle_finished_request("expired")
    assert thread.get_and_clear_finished_requests() == set()


@pytest.fixture
def status_logger(monkeypatch: pytest.MonkeyPatch) -> tuple[logging.Logger, list[logging.LogRecord]]:
    """Return an isolated logger plus the records it emits.

    A private Manager keeps the sample independent of a global
    logging.disable() left behind by another test in the same process.
    """
    logger = logging.Logger("mooncake-status-test", logging.DEBUG)
    logger.manager = logging.Manager(logging.RootLogger(logging.DEBUG))
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger.addHandler(_Capture())
    monkeypatch.setattr(pull_scheduler, "logger", logger)
    return logger, records


def _pending_lines(records: list[logging.LogRecord]) -> list[logging.LogRecord]:
    return [r for r in records if "pending_release" in r.getMessage()]


@pytest.mark.parametrize("debug_enabled", [False, True])
def test_delayed_free_status_loop_observes_only_in_debug(
    monkeypatch: pytest.MonkeyPatch,
    status_logger: tuple[logging.Logger, list[logging.LogRecord]],
    debug_enabled: bool,
) -> None:
    """DEBUG disabled skips the sample entirely; enabled samples once per window.

    The control loop must not pay for the diagnostic when DEBUG is off: no
    clock read and no queue sampling. When enabled, the first iteration
    samples a nonzero pending release and logs it exactly once.
    """
    logger, records = status_logger
    thread = make_sending_thread()
    thread.finished_requests.put("done")
    logger.setLevel(logging.DEBUG if debug_enabled else logging.INFO)
    clock = MagicMock(return_value=1000.0)
    monkeypatch.setattr(pull_scheduler, "time", SimpleNamespace(monotonic=clock))
    state_lock_mock = MagicMock()
    thread.state_lock = state_lock_mock  # type: ignore[assignment]
    finished_mock = MagicMock(wraps=thread.finished_requests)
    thread.finished_requests = finished_mock  # type: ignore[assignment]
    thread.stop_event.is_set = MagicMock(side_effect=[False, True])  # type: ignore[method-assign]
    sock = MagicMock()
    sock.recv_multipart.side_effect = zmq.Again()  # type: ignore[attr-defined]

    thread._run_busy_loop(sock)

    assert clock.call_count == int(debug_enabled)
    assert finished_mock.qsize.call_count == int(debug_enabled)
    assert len(_pending_lines(records)) == int(debug_enabled)
    state_lock_mock.__enter__.assert_not_called()
    sock.recv_multipart.assert_called_once()
    assert finished_mock.get_nowait() == "done"


def test_delayed_free_status_cadence_and_read_only(
    monkeypatch: pytest.MonkeyPatch, status_logger: tuple[logging.Logger, list[logging.LogRecord]]
) -> None:
    """The sample runs on its cadence and never reaps, locks or drains.

    An expired lease must stay in the ledger for the normal drain path, the
    bookkeeping snapshot must not move, and a drain by the hook must still
    return every queued id.
    """
    _, records = status_logger
    thread = make_sending_thread()
    clock = MagicMock(return_value=1000.0)
    monkeypatch.setattr(pull_scheduler, "time", SimpleNamespace(monotonic=clock))
    thread.add_delayed_request("expired")
    thread.add_delayed_request("done")
    thread._handle_finished_request("done")
    records.clear()  # the lease-finish debug line is not a status sample
    before = (dict(thread.delayed_free_requests), dict(thread.renewed_requests), thread.finished_requests.qsize())
    clock.return_value += 40  # The reporter must not reap the expired lease.

    thread._report_delayed_free_status()
    lines = _pending_lines(records)
    assert len(lines) == 1
    assert lines[0].getMessage() == "Mooncake delayed-free status: engine_id=engine-p pending_release=1"
    clock.return_value += DELAYED_FREE_STATUS_INTERVAL_SECONDS / 2
    thread._report_delayed_free_status()
    assert len(_pending_lines(records)) == 1
    clock.return_value += DELAYED_FREE_STATUS_INTERVAL_SECONDS / 2
    thread._report_delayed_free_status()
    assert len(_pending_lines(records)) == 2
    assert before == (
        dict(thread.delayed_free_requests),
        dict(thread.renewed_requests),
        thread.finished_requests.qsize(),
    )

    assert thread.get_and_clear_finished_requests() == {"done", "expired"}
    records.clear()
    clock.return_value += DELAYED_FREE_STATUS_INTERVAL_SECONDS
    thread._report_delayed_free_status()
    assert _pending_lines(records) == []  # Empty queues stay silent.


def test_delayed_free_status_failure_keeps_control_loop_running(
    monkeypatch: pytest.MonkeyPatch, status_logger: tuple[logging.Logger, list[logging.LogRecord]]
) -> None:
    """A failing sample is logged and the control loop keeps serving.

    The reporter shares the sending thread with DONE and heartbeat handling,
    so an observation error must be swallowed and the loop must still reach
    the socket receive path.
    """
    _, records = status_logger
    thread = make_sending_thread()
    monkeypatch.setattr(pull_scheduler, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    finished_mock = MagicMock()
    finished_mock.qsize.side_effect = RuntimeError("observation failed")
    thread.finished_requests = finished_mock  # type: ignore[assignment]
    thread.stop_event.is_set = MagicMock(side_effect=[False, True])  # type: ignore[method-assign]
    sock = MagicMock()
    sock.recv_multipart.side_effect = zmq.Again()  # type: ignore[attr-defined]

    thread._run_busy_loop(sock)

    assert [r.getMessage() for r in records] == ["Mooncake delayed-free status report failed"]
    sock.recv_multipart.assert_called_once()


def test_recving_thread_reuses_socket_after_ack_and_discards_it_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = MooncakeSchedulerRecvingThread(threading.Event())
    socket = MagicMock()
    thread._get_remote_socket = MagicMock(return_value=socket)  # type: ignore[method-assign]
    thread._return_remote_socket = MagicMock()  # type: ignore[method-assign]
    send = MagicMock()
    recv = MagicMock(return_value=ACK_MSG)
    monkeypatch.setattr(
        pull_scheduler,
        "ensure_zmq_send",
        send,
    )
    monkeypatch.setattr(
        pull_scheduler,
        "ensure_zmq_recv",
        recv,
    )

    thread._send_done_recving("10.0.0.1", 6000, "request-p")

    path = "tcp://10.0.0.1:6000"
    thread._get_remote_socket.assert_called_once_with(path)
    thread._return_remote_socket.assert_called_once_with(path, socket)
    socket.close.assert_not_called()

    recv.return_value = b"not-ack"
    with pytest.raises(RuntimeError, match="Unexpected.*completion response"):
        thread._send_done_recving("10.0.0.1", 6000, "request-p")

    socket.close.assert_called_once_with(linger=0)
    assert thread._return_remote_socket.call_count == 1


def test_recving_thread_socket_pool_creates_once_and_reuses_by_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = MooncakeSchedulerRecvingThread(threading.Event())
    context = MagicMock()
    socket = MagicMock()
    context_cls = MagicMock(return_value=context)
    make_socket = MagicMock(return_value=socket)
    monkeypatch.setattr(
        pull_scheduler.zmq,
        "Context",
        context_cls,
    )
    monkeypatch.setattr(
        pull_scheduler,
        "make_zmq_socket",
        make_socket,
    )
    path = "tcp://10.0.0.1:6000"

    first = thread._get_remote_socket(path)
    thread._return_remote_socket(path, first)
    second = thread._get_remote_socket(path)

    assert first is second is socket
    context_cls.assert_called_once_with()
    make_socket.assert_called_once_with(
        ctx=context,
        path=path,
        socket_type=zmq.REQ,  # type: ignore[attr-defined]
        bind=False,
    )
    assert socket.setsockopt.call_count == 2


def test_base_scheduler_clips_attention_and_keeps_mamba_state_blocks() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.num_speculative_tokens = 2
    scheduler.kv_cache_groups = [
        make_group(make_full_spec()),
        make_group(make_mamba_spec(), MambaManager.config(num_speculative_blocks=2)),
    ]

    result = scheduler._get_transfer_block_ids(
        ([10, 11, 12, 13], [20, 21, 22, 23]),
        prompt_len=17,
    )

    assert result == ([10, 11], [20, 21])


@pytest.mark.parametrize(
    "prompt_len,extra_retained_tokens,expected",
    [
        (17, 0, [100, 101]),
        (128, 0, [103, 104, 105, 106, 107]),
        (129, 0, [104, 105, 106, 107, 108]),
        (128, 3, [102, 103, 104, 105, 106, 107]),
        # Replay needs token 63 (page 3); the ordinary window starts in page 4.
        (129, 3, [103, 104, 105, 106, 107, 108]),
    ],
)
def test_pull_publishes_swa_tail_after_trimming_speculative_blocks(prompt_len, extra_retained_tokens, expected) -> None:
    scheduler = make_pull_scheduler()
    policy = SlidingWindowManager.config(sliding_window=64, extra_retained_tokens=extra_retained_tokens)
    scheduler.kv_cache_groups = [make_group(make_attention_spec(), policy)]
    assert scheduler._get_transfer_block_ids((list(range(100, 112)),), prompt_len) == (expected,)


@pytest.mark.parametrize("extra_retained_tokens,first_block", [(0, 107), (16, 106)])
def test_pull_swa_tail_uses_shared_group_policy(extra_retained_tokens, first_block) -> None:
    scheduler = make_pull_scheduler()
    policy = SlidingWindowManager.config(sliding_window=128, extra_retained_tokens=extra_retained_tokens)
    group = make_group(make_attention_spec(), policy)
    group.kv_cache_specs["layer.1"] = replace(make_attention_spec(), head_size=16)
    scheduler.kv_cache_groups = [group, make_group(make_full_spec())]
    blocks = (list(range(100, 120)), list(range(200, 220)))
    assert scheduler._get_transfer_block_ids(blocks, 256) == (list(range(first_block, 116)), list(range(200, 216)))
    # Push and Pull share the same SWA suffix publication contract.
    assert MooncakeBaseConnectorScheduler._get_transfer_block_ids(scheduler, blocks, 256) == (
        list(range(first_block, 116)),
        list(range(200, 216)),
    )
    # Intermediate P chunks still publish every allocated page.
    partial = tuple(group[:4] for group in blocks)
    assert scheduler._get_transfer_block_ids(partial, 256) == partial


def test_get_num_new_matched_tokens_records_local_prefix() -> None:
    scheduler = make_pull_scheduler()
    request = make_request(kv_transfer_params={"do_remote_prefill": True})

    count, is_async = scheduler.get_num_new_matched_tokens(request, num_computed_tokens=16)

    assert (count, is_async) == (16, True)
    assert request.kv_transfer_params["num_computed_tokens"] == 16


def test_update_after_alloc_and_build_metadata() -> None:
    scheduler = make_pull_scheduler()
    request = make_request(
        request_id="request-d",
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([20, 21],),
            "remote_engine_id": "engine-p",
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
            "remote_num_prompt_tokens": 31,
            "num_computed_tokens": 16,
        },
    )

    scheduler.update_state_after_alloc(request, make_blocks(), num_external_tokens=16)
    metadata = scheduler.build_connector_meta(MagicMock())

    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert metadata.reqs_in_batch == {"request-d"}
    assert metadata.requests["request-d"].local_block_ids == ([10, 11],)
    assert metadata.requests["request-d"].local_full_block_ids == ([1, 2, 10, 11],)
    assert scheduler._reqs_need_recv == {}


def test_zero_external_tokens_acknowledges_without_worker_transfer() -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    request = make_request(
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([20],),
            "remote_engine_id": "engine-p",
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
        }
    )

    scheduler.update_state_after_alloc(request, make_blocks(), num_external_tokens=0)

    assert scheduler._reqs_need_recv == {}
    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")


def test_request_finished_acks_unallocated_remote_prefill() -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    request = make_request(
        request_id="request-d",
        status=RequestStatus.FINISHED_ABORTED,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
            "remote_block_ids": ([20, 21],),
        },
    )

    delay_free, params = scheduler.request_finished(request, ([],))

    assert delay_free is False
    assert params is None
    assert request.kv_transfer_params["do_remote_prefill"] is False
    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")
    assert "request-d" not in scheduler._reqs_need_recv


def test_request_finished_does_not_ack_prefill_already_queued_for_workers() -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    request = make_request(
        request_id="request-d",
        status=RequestStatus.FINISHED_ABORTED,
        kv_transfer_params={
            "do_remote_prefill": False,
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
        },
    )
    scheduler._reqs_need_recv["request-d"] = (request, ([10],), ([10],), 16)

    delay_free, params = scheduler.request_finished(request, ([],))

    assert (delay_free, params) == (False, None)
    scheduler._recving_thread.add_request.assert_not_called()
    assert scheduler._reqs_need_recv["request-d"][3] == 16


def make_checkpoint_producer():
    scheduler = make_pull_scheduler()
    scheduler.ascend_config.gdn_internal_prefill_checkpoints = True
    scheduler.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_cache_retention_interval=0),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, use_ubatching=False
        ),
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls=None),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer",
            kv_connector_extra_config={"prefill": {"tp_size": 4}, "decode": {"tp_size": 2}},
        ),
    )
    return scheduler


@pytest.mark.parametrize("speculative_blocks", [0, 3])
@pytest.mark.parametrize("prompt_len", [129792, 131123])
def test_checkpoint_producer_exposes_only_terminal_state(prompt_len, speculative_blocks):
    scheduler = make_checkpoint_producer()
    scheduler._sending_thread = MagicMock()
    state = replace(
        make_mamba_spec(block_size=1664),
    )
    mamba_policy = MambaManager.config(
        enable_prefix_caching=True,
        num_prefill_checkpoint_blocks=1,
        num_speculative_blocks=speculative_blocks,
    )
    scheduler.kv_cache_groups = [
        make_group(make_full_spec(block_size=1664)),
        make_group(state, mamba_policy),
        make_group(state, mamba_policy),
    ]
    request = make_request(
        prompt_token_ids=[1] * prompt_len,
        num_prompt_tokens=prompt_len,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
    )
    prompt_blocks = (prompt_len + 1663) // 1664
    attention = list(range(100, 100 + prompt_blocks))
    # The penultimate column contains a local checkpoint on vLLM 0.35.0.
    # With detached checkpoints the same column may be a placeholder.
    prefix = [0] * (prompt_blocks - 2)
    drafts = list(range(300, 300 + speculative_blocks))
    blocks = (attention + drafts, prefix + [41, 42] + drafts, prefix + [0, 52] + drafts)
    delay_free, params = scheduler.request_finished(request, blocks)

    assert delay_free and params is not None
    assert params["remote_num_prompt_tokens"] == prompt_len
    assert params["remote_block_ids"] == (attention, [42], [52])
    scheduler._sending_thread.add_delayed_request.assert_called_once_with(request.request_id)


def test_checkpoint_producer_uses_prompt_embed_length() -> None:
    scheduler = make_checkpoint_producer()
    scheduler._sending_thread = MagicMock()
    state = replace(
        make_mamba_spec(block_size=16),
    )
    scheduler.kv_cache_groups = [
        make_group(make_full_spec(block_size=16)),
        make_group(state, MambaManager.config(enable_prefix_caching=True, num_prefill_checkpoint_blocks=1)),
    ]
    prompt_len = 32
    request = make_request(
        prompt_token_ids=None,
        prompt_embeds=torch.zeros(prompt_len, 4),
        num_prompt_tokens=prompt_len,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
    )

    delay_free, params = scheduler.request_finished(request, ([10, 11], [20, 21]))

    assert delay_free and params is not None
    assert params["remote_num_prompt_tokens"] == prompt_len


@pytest.mark.parametrize(
    ("blocks", "speculative_blocks", "expected"),
    [([0, 0, 41, 42, 99], 1, [42]), ([42], 0, [42])],
)
def test_checkpoint_producer_uses_terminal_state_page(blocks, speculative_blocks, expected):
    scheduler = make_checkpoint_producer()
    scheduler.kv_cache_groups = [
        make_group(
            make_mamba_spec(),
            MambaManager.config(
                enable_prefix_caching=True,
                num_prefill_checkpoint_blocks=1,
                num_speculative_blocks=speculative_blocks,
            ),
        )
    ]
    assert scheduler._get_transfer_block_ids((blocks,), prompt_len=32) == (expected,)


def test_request_finished_delays_blocks_and_builds_remote_params() -> None:
    scheduler = make_pull_scheduler()
    scheduler._sending_thread = MagicMock()
    request = make_request(
        request_id="request-p",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
        output_token_ids=[123],
    )

    delay_free, params = scheduler.request_finished(request, ([10, 11, 12],))

    assert delay_free is True
    assert params is not None
    assert params["remote_block_ids"] == ([10, 11],)
    assert params["remote_request_id"] == "request-p"
    assert params["remote_kv_lease_duration"] == scheduler._kv_lease_duration
    assert params["last_token_id"] == 123
    scheduler._sending_thread.add_delayed_request.assert_called_once()


@pytest.mark.parametrize("status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR])
def test_request_finished_before_allocation_releases_remote_blocks_once(status: RequestStatus) -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    request = make_request(
        request_id="rejected-d",
        prompt_token_ids=[0],
        status=status,
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([20], [30, 31]),
            "remote_engine_id": "engine-p",
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
        },
    )

    # Includes the pre-aborted request submitted by AsyncLLM after an API 400.
    assert scheduler.request_finished(request, ([], [])) == (False, None)
    assert scheduler.request_finished(request, ([], [])) == (False, None)

    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")
    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert not scheduler._reqs_need_recv
    assert not scheduler._reqs_recv_info


def test_rejected_consumer_completes_producer_delayed_free_without_timeout() -> None:
    producer = make_pull_scheduler()
    producer._sending_thread = make_sending_thread()
    request_p = make_request(
        request_id="request-p",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
    )
    delay_free, params = producer.request_finished(request_p, ([10, 11],))
    assert delay_free
    assert "request-p" in producer._sending_thread.delayed_free_requests

    consumer = make_pull_scheduler()
    consumer._recving_thread = MagicMock()
    consumer._recving_thread.add_request.side_effect = lambda host, port, req_id: (
        producer._sending_thread._handle_finished_request(req_id)
    )
    request_d = make_request(status=RequestStatus.FINISHED_ABORTED, kv_transfer_params=params)
    assert consumer.request_finished(request_d, ([],)) == (False, None)

    # The actual producer completion path returns the held request to vLLM.
    output = SimpleNamespace(finished_recving=set(), finished_sending=None)
    producer.update_connector_output(output)
    assert output.finished_sending == {"request-p"}
    assert not producer._reqs_need_send
    assert not producer._sending_thread.delayed_free_requests


def test_cancel_after_allocation_waits_for_worker_completion() -> None:
    scheduler = make_pull_scheduler()
    scheduler.kv_transfer_config = SimpleNamespace(kv_load_failure_policy="fail")
    scheduler._recving_thread = MagicMock()
    request = make_request(
        request_id="request-d",
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([20],),
            "remote_engine_id": "engine-p",
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
        },
    )
    scheduler.update_state_after_alloc(request, make_blocks(), num_external_tokens=16)
    request.status = RequestStatus.FINISHED_ABORTED

    assert scheduler.request_finished(request, ([],)) == (False, None)
    scheduler._recving_thread.add_request.assert_not_called()
    assert "request-d" in scheduler._reqs_need_recv
    assert "request-d" in scheduler._reqs_recv_info

    output = SimpleNamespace(finished_recving={"request-d"}, finished_sending=None, failed_recving=set())
    scheduler.update_connector_output(output)
    scheduler.update_connector_output(output)
    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")
    assert not scheduler._reqs_recv_info


def test_request_finished_after_zero_external_tokens_does_not_repeat_ack() -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    request = make_request(
        kv_transfer_params={
            "do_remote_prefill": True,
            "remote_block_ids": ([20],),
            "remote_engine_id": "engine-p",
            "remote_host": "10.0.0.1",
            "remote_port": 6000,
            "remote_request_id": "request-p",
        },
    )
    scheduler.update_state_after_alloc(request, make_blocks(), num_external_tokens=0)
    request.status = RequestStatus.FINISHED_ABORTED
    assert scheduler.request_finished(request, ([],)) == (False, None)
    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")


@pytest.mark.parametrize("missing", ["remote_host", "remote_port", "remote_request_id"])
def test_rejected_consumer_without_remote_address_does_not_send_done(missing: str) -> None:
    scheduler = make_pull_scheduler()
    scheduler._recving_thread = MagicMock()
    params = {
        "do_remote_prefill": True,
        "remote_block_ids": ([20],),
        "remote_host": "10.0.0.1",
        "remote_port": 6000,
        "remote_request_id": "request-p",
    }
    del params[missing]
    request = make_request(status=RequestStatus.FINISHED_ABORTED, kv_transfer_params=params)

    assert scheduler.request_finished(request, ([],)) == (False, None)
    scheduler._recving_thread.add_request.assert_not_called()


@pytest.mark.parametrize("failed", [False, True])
def test_update_connector_output_routes_worker_completion_and_scheduler_ack(failed: bool) -> None:
    scheduler = make_pull_scheduler()
    scheduler.kv_transfer_config = SimpleNamespace(kv_load_failure_policy="fail")
    scheduler._recving_thread = MagicMock()
    scheduler._sending_thread = MagicMock()
    scheduler._sending_thread.get_and_clear_finished_requests.return_value = {"request-p"}
    scheduler._reqs_recv_info["request-d"] = ("10.0.0.1", 6000, "request-p")
    scheduler._reqs_need_send["request-p"] = time.time()
    output = SimpleNamespace(
        finished_recving={"request-d"},
        finished_sending=None,
        failed_recving={"request-d"} if failed else set(),
    )

    scheduler.update_connector_output(output)  # type: ignore[arg-type]

    scheduler._recving_thread.add_request.assert_called_once_with("10.0.0.1", 6000, "request-p")
    assert output.finished_sending == {"request-p"}
    assert scheduler._reqs_need_send == {}


class _StopLoop(BaseException):
    """Stop an otherwise unbounded thread loop after one test iteration."""


def test_base_scheduler_detects_state_and_compressed_prefill_truncation() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))

    def set_layouts(*specs):
        scheduler.kv_cache_groups = [KVCacheGroupSpec([f"layer.{i}"], spec) for i, spec in enumerate(specs)]

    set_layouts(make_full_spec())
    assert scheduler._needs_prefill_token_truncation() is False

    scheduler.vllm_config.model_config.hf_config.compress_ratios = [2]
    assert scheduler._needs_prefill_token_truncation() is True

    scheduler.vllm_config.model_config.hf_config.compress_ratios = None
    set_layouts(make_full_spec(), make_mamba_spec())
    assert scheduler._needs_prefill_token_truncation() is True

    set_layouts(make_full_spec(), make_circular_spec())
    assert scheduler._needs_prefill_token_truncation() is False


def test_truncate_request_for_prefill_is_idempotent_for_token_ids() -> None:
    request = make_request(
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        _all_token_ids=[1, 2, 3],
        kv_transfer_params={},
        max_tokens=8,
    )

    request.block_hashes = ["full-prompt-hash"]
    truncate_request_for_prefill(request, hash_block_size=2)
    truncate_request_for_prefill(request, hash_block_size=2)

    assert request.prompt_token_ids == [1, 2]
    assert request._all_token_ids == [1, 2]
    assert request.num_prompt_tokens == 2
    assert request.max_tokens == 1
    assert request.kv_transfer_params["_p_side_truncated"] is True
    request.truncate_block_hashes.assert_called_once_with(2, 0)


def test_truncate_request_for_prefill_supports_prompt_embeddings() -> None:
    prompt_embeds = torch.arange(12).reshape(3, 4)
    request = make_request(
        prompt_token_ids=None,
        prompt_embeds=prompt_embeds,
        num_prompt_tokens=3,
        _all_token_ids=[1, 2, 3],
        kv_transfer_params={},
    )

    truncate_request_for_prefill(request, hash_block_size=2)

    assert torch.equal(request.prompt_embeds, prompt_embeds[:2])
    assert request.num_prompt_tokens == 2


def test_sending_busy_loop_serves_metadata_and_completion_ack() -> None:
    thread = make_sending_thread()
    thread._handle_finished_request = MagicMock()  # type: ignore[method-assign]
    encoder = msgspec.msgpack.Encoder()
    socket = MagicMock()
    socket.recv_multipart.side_effect = [
        [b"worker", b"", encoder.encode((b"get_meta_msg",))],
        [b"worker", b"", encoder.encode((b"done_recving_msg", "request-p"))],
        _StopLoop(),
    ]

    with pytest.raises(_StopLoop):
        thread._run_busy_loop(socket)

    assert socket.send_multipart.call_args_list == [
        call((b"worker", b"", thread.encoded_metadata)),
        call((b"worker", b"", ACK_MSG)),
    ]
    thread._handle_finished_request.assert_called_once_with("request-p")


def test_recving_run_discards_failed_completion_and_cleans_queue() -> None:
    ready_event = threading.Event()
    thread = MooncakeSchedulerRecvingThread(ready_event)
    request = ("10.0.0.1", 6000, "request-p")
    thread.request_queue.put(request)
    thread.request_queue.put(None)
    # Pending work after the stop sentinel must also be cleared on exit.
    thread.request_queue.put(("10.0.0.2", 6000, "pending"))
    thread._send_done_recving = MagicMock(side_effect=RuntimeError("network error"))  # type: ignore[method-assign]

    thread.run()

    assert ready_event.is_set()
    thread._send_done_recving.assert_called_once_with(*request)
    assert thread.request_queue.empty()
    assert thread.request_queue.unfinished_tasks == 0


def test_set_worker_metadata_starts_only_one_producer_sending_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_pull_scheduler()
    scheduler.kv_transfer_config = SimpleNamespace(is_kv_producer=True)
    scheduler.side_channel_host = "127.0.0.1"
    scheduler.side_channel_port = 6000
    scheduler.tp_size = 2
    scheduler.pp_size = 1
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.ascend_config.kvpp_config.size = 2
    created: list[MagicMock] = []

    def make_fake_thread(*args, **_kwargs):
        fake = MagicMock()
        ready_event = args[-1]
        fake.start.side_effect = ready_event.set
        fake.is_alive.return_value = True
        created.append(fake)
        return fake

    thread_cls = MagicMock(side_effect=make_fake_thread)
    monkeypatch.setattr(
        pull_scheduler,
        "MooncakeSchedulerSendingThread",
        thread_cls,
    )
    metadata = {0: make_transfer_metadata()}

    scheduler.set_xfer_handshake_metadata_from_workers(metadata)
    scheduler.set_xfer_handshake_metadata_from_workers(metadata)

    thread_cls.assert_called_once()
    assert thread_cls.call_args.args[-2] is True
    created[0].start.assert_called_once_with()


def test_set_worker_metadata_is_ignored_on_consumer() -> None:
    scheduler = make_pull_scheduler()
    scheduler.kv_transfer_config = SimpleNamespace(is_kv_producer=False)

    scheduler.set_xfer_handshake_metadata_from_workers({0: make_transfer_metadata()})

    assert scheduler._sending_thread is None


@pytest.fixture
def prefix_connector():
    result = MooncakePullConnector.__new__(MooncakePullConnector)
    result._local_decode_benchmark = False
    result.connector_scheduler = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    result.connector_scheduler.need_truncate = True
    result.connector_scheduler.kv_cache_config = SimpleNamespace(hash_block_size=128)
    result.connector_scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
    result.connector_scheduler._heartbeat_thread = None
    return result


def make_prefix_request(num_tokens, params, use_embeds=False, block_hasher=None):
    request = Request(
        request_id="prefill",
        block_hasher=block_hasher,
        prompt_token_ids=None if use_embeds else list(range(num_tokens)),
        prompt_embeds=torch.zeros(num_tokens, 4) if use_embeds else None,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
    )
    request.kv_transfer_params = params
    return request


@pytest.mark.parametrize("num_tokens", [512, 513, 514])
@pytest.mark.parametrize("use_embeds", [False, True])
def test_truncation_precedes_prefix_lookup(prefix_connector, num_tokens, use_embeds):
    request = make_prefix_request(num_tokens, {"do_remote_decode": True}, use_embeds)

    # Scheduler.add_request calls this facade before querying the prefix cache.
    prefix_connector.on_new_request(request)
    assert request.num_prompt_tokens == num_tokens - 1
    assert len(request.all_token_ids) == num_tokens - 1
    if use_embeds:
        assert request.prompt_embeds.shape[0] == num_tokens - 1
    else:
        assert request.prompt_token_ids == list(range(num_tokens - 1))
    assert request.max_tokens == 1
    assert request.kv_transfer_params["_p_side_truncated"] is True

    # A warm cache can return only complete blocks before the final token.
    # In particular, raw 513 must yield a 384-token hit, not 512.
    local_hit = ((request.num_prompt_tokens - 1) // 128) * 128
    assert local_hit == {512: 384, 513: 384, 514: 512}[num_tokens]
    assert prefix_connector.get_num_new_matched_tokens(request, local_hit) == (0, False)
    assert request.num_prompt_tokens - local_hit > 0

    # Reentry/preemption must not remove another token.
    prefix_connector.on_new_request(request)
    assert prefix_connector.get_num_new_matched_tokens(request, local_hit) == (0, False)
    assert request.num_prompt_tokens == num_tokens - 1


@pytest.mark.parametrize(("lookahead", "tail", "use_embeds"), [(2, 0, True), (0, 1, False)])
@pytest.mark.parametrize("disable_native_api", [False, True])
def test_prefill_keeps_valid_prefix_hashes_without_rehashing(
    prefix_connector, lookahead, tail, use_embeds, disable_native_api, monkeypatch
):
    scheduler = prefix_connector.connector_scheduler
    scheduler.vllm_config.num_hash_lookahead_tokens = lookahead
    hash_size = scheduler.kv_cache_config.hash_block_size
    length = 2 * hash_size + lookahead + tail
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("test-seed"), raising=False)
    hash_prompt = get_request_block_hasher(hash_size, sha256, lookahead)
    counted_hasher = MagicMock(wraps=hash_prompt)
    request = make_prefix_request(length, {"do_remote_decode": True}, use_embeds, counted_hasher)
    expected = make_prefix_request(length - 1, {}, use_embeds, hash_prompt)
    assert len(request.block_hashes) == 2
    if disable_native_api:
        monkeypatch.setattr(request, "truncate_block_hashes", None, raising=False)
    counted_hasher.reset_mock()

    prefix_connector.on_new_request(request)
    prefix_connector.on_new_request(request)

    assert request.num_prompt_tokens == length - 1
    assert request.block_hashes == expected.block_hashes
    assert not request._prompt_embeds_per_block_hashes
    counted_hasher.assert_not_called()


@pytest.mark.parametrize("params", [None, {}, {"do_remote_prefill": True}, {"do_remote_decode": False}])
def test_non_producer_requests_are_not_truncated(prefix_connector, params):
    request = make_prefix_request(513, params)
    prefix_connector.on_new_request(request)
    assert request.num_prompt_tokens == 513
    assert len(request.all_token_ids) == 513
    assert request.max_tokens == 8
    if params and params.get("do_remote_prefill"):
        assert prefix_connector.get_num_new_matched_tokens(request, 128) == (384, True)
        assert request.num_prompt_tokens == 513


@pytest.mark.parametrize("need_truncate,num_tokens", [(False, 513), (True, 1)])
def test_truncation_guards(prefix_connector, need_truncate, num_tokens):
    prefix_connector.connector_scheduler.need_truncate = need_truncate
    request = make_prefix_request(num_tokens, {"do_remote_decode": True})
    prefix_connector.on_new_request(request)
    assert request.num_prompt_tokens == num_tokens
    assert request.max_tokens == 8
    assert "_p_side_truncated" not in request.kv_transfer_params


def test_matched_token_query_does_not_change_prompt_length(prefix_connector):
    request = make_prefix_request(513, {"do_remote_decode": True})
    # Protect against reintroducing the late mutation, after a 512-token hit.
    assert prefix_connector.get_num_new_matched_tokens(request, 512) == (0, False)
    assert request.num_prompt_tokens == 513
    assert len(request.all_token_ids) == 513


def test_recving_thread_does_not_requeue_failed_notification() -> None:
    thread = MooncakeSchedulerRecvingThread(threading.Event())
    thread.add_request("10.0.0.1", 6000, "failed")
    thread.add_request("10.0.0.2", 6000, "healthy")
    thread.request_queue.put(None)
    thread._send_done_recving = MagicMock(side_effect=[RuntimeError("unreachable"), None])

    thread.run()

    assert thread._send_done_recving.call_args_list == [
        call("10.0.0.1", 6000, "failed"),
        call("10.0.0.2", 6000, "healthy"),
    ]
    assert thread.request_queue.empty()
    assert thread.request_queue.unfinished_tasks == 0


def test_recving_thread_shutdown_wakes_idle_thread() -> None:
    thread = MooncakeSchedulerRecvingThread(threading.Event())
    thread.start()
    assert thread.ready_event.wait(timeout=5)

    thread.shutdown()
    thread.shutdown()

    assert not thread.is_alive()
    assert thread.request_queue.empty()
    assert thread.request_queue.unfinished_tasks == 0


def test_recving_thread_shutdown_closes_resources_in_owner_thread() -> None:
    thread = MooncakeSchedulerRecvingThread(threading.Event())
    socket = MagicMock()
    context = MagicMock()
    cleanup_threads = []
    socket.close.side_effect = lambda **kwargs: cleanup_threads.append(threading.get_ident())
    context.destroy.side_effect = lambda **kwargs: cleanup_threads.append(threading.get_ident())

    def send_done(*args):
        thread._return_remote_socket("tcp://10.0.0.1:6000", socket)
        thread.zmq_context = context
        thread.stop_event.set()

    thread._send_done_recving = MagicMock(side_effect=send_done)
    thread.add_request("10.0.0.1", 6000, "first")
    thread.add_request("10.0.0.1", 6000, "pending")
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    thread.shutdown()

    socket.close.assert_called_once_with(linger=0)
    context.destroy.assert_called_once_with(linger=0)
    assert cleanup_threads == [thread.ident, thread.ident]
    assert not thread.remote_sockets
    assert thread.zmq_context is None
    assert thread.request_queue.empty()
    assert thread.request_queue.unfinished_tasks == 0
    assert thread._send_done_recving.call_count == 1


def test_sending_thread_shutdown_exits_receive_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    thread = make_sending_thread()
    socket = MagicMock()
    context = MagicMock()
    context.__enter__.return_value = socket
    monkeypatch.setattr(pull_scheduler, "zmq_ctx", MagicMock(return_value=context))

    def recv():
        thread.stop_event.wait(timeout=5)
        raise zmq.Again()  # type: ignore[attr-defined]

    socket.recv_multipart.side_effect = recv
    thread.add_delayed_request("pending")
    thread.start()
    assert thread.ready_event.wait(timeout=5)
    thread.shutdown()
    thread.shutdown()

    assert not thread.is_alive()
    context.__exit__.assert_called_once()
    assert not thread.delayed_free_requests
    assert thread.finished_requests.empty()


def test_scheduler_shutdown_stops_threads_and_clears_request_state() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MagicMock()
    scheduler._sending_thread = MagicMock()
    scheduler._recving_thread = MagicMock()
    scheduler._reqs_need_recv["recv"] = MagicMock()
    scheduler._reqs_need_send["send"] = time.time()
    scheduler._reqs_in_batch.add("recv")
    scheduler._reqs_recv_info["recv"] = ("10.0.0.1", 6000, "remote")
    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    connector.connector_scheduler = scheduler

    connector.shutdown()

    scheduler._heartbeat_thread.shutdown.assert_called_once()
    scheduler._sending_thread.shutdown.assert_called_once()
    scheduler._recving_thread.shutdown.assert_called_once()
    assert not scheduler._reqs_need_recv
    assert not scheduler._reqs_need_send
    assert not scheduler._reqs_in_batch
    assert not scheduler._reqs_recv_info


@pytest.mark.parametrize("sizes", [[0, 1, 8], [0, 0, 0]])
def test_sending_thread_aligns_indexer_replication_sizes_by_layer(sizes) -> None:
    first = replace(
        make_transfer_metadata(layer_names=["layer.0", "layer.1", "layer.2"]),
        indexer_replication_sizes=sizes,
    )
    second = replace(
        make_transfer_metadata(layer_names=["layer.2", "layer.1", "layer.0"]),
        indexer_replication_sizes=list(reversed(sizes)),
    )
    thread = make_sending_thread({0: first, 1: second}, tp_size=2)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )
    assert decoded.metadata_by_pp_rank[0].indexer_replication_sizes == sizes


@pytest.mark.parametrize("other_sizes", [[1], [8]])
def test_sending_thread_rejects_inconsistent_indexer_replication_sizes(other_sizes) -> None:
    first = replace(make_transfer_metadata(), indexer_replication_sizes=[0])
    second = replace(make_transfer_metadata(), indexer_replication_sizes=other_sizes)
    with pytest.raises(ValueError, match="indexer_replication_sizes"):
        make_sending_thread({0: first, 1: second}, tp_size=2)


def test_sending_thread_merges_replication_for_split_layers() -> None:
    workers: dict[int | tuple[int, ...], object] = {
        rank: replace(
            make_transfer_metadata(layer_names=[layer]),
            indexer_replication_sizes=[0 if rank == 0 else 8],
        )
        for rank, layer in enumerate(["layer.0", "layer.1"])
    }
    thread = make_sending_thread(workers, tp_size=2, use_kv_pp=True)
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )
    assert decoded.metadata_by_pp_rank[0].indexer_replication_sizes == [0, 8]


def test_sending_thread_publishes_cp_interleave() -> None:
    metadata = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=128)
    thread = make_sending_thread({0: metadata})
    decoded: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
        thread.encoded_metadata, type=MooncakeTransferMetadataGroups
    )
    assert decoded.metadata_by_pp_rank[0].cp_kv_cache_interleave_size == 128


def test_sending_thread_rejects_inconsistent_cp_interleave() -> None:
    first = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=128)
    second = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=256)
    with pytest.raises(ValueError, match="cp_kv_cache_interleave_size"):
        make_sending_thread({0: first, 1: second}, tp_size=2)


def heartbeat_request(request_id: str = "request-d", **overrides):
    params = dict(
        do_remote_prefill=True,
        remote_engine_id="engine-p",
        remote_host="127.0.0.1",
        remote_port=6000,
        remote_request_id="request-p",
        remote_num_prompt_tokens=32,
        remote_kv_lease_duration=30,
        remote_block_ids=([20, 21],),
    )
    params.update(overrides)
    return make_request(request_id=request_id, kv_transfer_params=params)


@pytest.mark.parametrize("duration", [6, 7, 120, 600])
def test_producer_lease_configuration_is_validated_at_consumer_admission(duration: int) -> None:
    producer = make_pull_scheduler()
    producer._kv_lease_duration = duration
    producer._sending_thread = MagicMock()
    request_p = make_request(
        request_id="request-p",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
        output_token_ids=[123],
    )
    delay_free, params = producer.request_finished(request_p, ([10, 11],))
    assert delay_free and params is not None
    assert params["remote_kv_lease_duration"] == duration

    consumer = make_pull_scheduler()
    consumer._kv_lease_duration = duration
    consumer._heartbeat_thread = MooncakeHeartbeatThread(duration // 6)
    request_d = make_request(request_id="request-d", kv_transfer_params=params)
    consumer.on_new_request(request_d)

    assert consumer._heartbeat_thread.requests == {"request-d": ("10.0.0.10", 6000, "request-p")}
    assert not consumer._reqs_need_recv  # Validation precedes allocation and READ scheduling.


@pytest.mark.parametrize("producer_duration, consumer_duration", [(120, 600), (600, 120), (60, 120), (120, 60)])
def test_lease_mismatch_is_rejected_before_heartbeat_registration(producer_duration, consumer_duration) -> None:
    scheduler = make_pull_scheduler()
    scheduler._kv_lease_duration = consumer_duration
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(consumer_duration // 6)
    request = heartbeat_request(remote_kv_lease_duration=producer_duration)

    with pytest.raises(ValueError, match="kv_lease_duration mismatch") as exc:
        scheduler.on_new_request(request)

    assert f"P (127.0.0.1:6000)={producer_duration}s" in str(exc.value)
    assert f"D={consumer_duration}s" in str(exc.value)
    assert not scheduler._heartbeat_thread.requests
    assert not scheduler._reqs_need_recv and not scheduler._reqs_recv_info


@pytest.mark.parametrize("remote_duration", [None, True, False, 0, -1, 5, 30.0, "30"])
def test_invalid_producer_lease_configuration_is_rejected(remote_duration) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    request = heartbeat_request(remote_kv_lease_duration=remote_duration)

    with pytest.raises(ValueError, match="producer must provide remote_kv_lease_duration"):
        scheduler.on_new_request(request)

    assert not scheduler._heartbeat_thread.requests
    assert not scheduler._reqs_need_recv


def test_missing_producer_lease_configuration_does_not_assume_a_default() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    request = heartbeat_request()
    del request.kv_transfer_params["remote_kv_lease_duration"]

    with pytest.raises(ValueError, match="Upgrade P before D"):
        scheduler.on_new_request(request)

    assert not scheduler._heartbeat_thread.requests


def test_lease_configuration_is_validated_once_for_unchanged_producer(monkeypatch) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    validate = MagicMock(wraps=scheduler._validate_remote_lease_duration)
    monkeypatch.setattr(scheduler, "_validate_remote_lease_duration", validate)

    scheduler.on_new_request(heartbeat_request())
    scheduler.on_new_request(heartbeat_request(request_id="second-request-d"))

    validate.assert_called_once_with(30, "127.0.0.1", 6000)
    assert set(scheduler._heartbeat_thread.requests) == {"request-d", "second-request-d"}


def test_producer_validation_expires_without_extending_ttl_on_cache_hits(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MagicMock()
    validate = MagicMock(wraps=scheduler._validate_remote_lease_duration)
    monkeypatch.setattr(scheduler, "_validate_remote_lease_duration", validate)

    scheduler.on_new_request(heartbeat_request())
    clock.return_value = 599.0
    scheduler.on_new_request(heartbeat_request(request_id="before-expiry"))
    assert validate.call_count == 1

    clock.return_value = 600.0
    scheduler.on_new_request(heartbeat_request(request_id="at-expiry"))
    assert validate.call_count == 2
    clock.return_value = 1199.0
    scheduler.on_new_request(heartbeat_request(request_id="renewed-validation"))
    assert validate.call_count == 2


def test_new_producer_validation_removes_expired_endpoints(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MagicMock()
    scheduler.on_new_request(heartbeat_request())

    clock.return_value = 600.0
    scheduler.on_new_request(heartbeat_request(request_id="new-producer", remote_host="127.0.0.2"))

    assert dict(scheduler._validated_producer_leases) == {("127.0.0.2", 6000): ("engine-p", 30)}


def test_producer_validation_cache_evicts_lru_and_revalidates(monkeypatch) -> None:
    monkeypatch.setattr(pull_scheduler, "PRODUCER_LEASE_CACHE_MAX_SIZE", 2)
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MagicMock()
    validate = MagicMock(wraps=scheduler._validate_remote_lease_duration)
    monkeypatch.setattr(scheduler, "_validate_remote_lease_duration", validate)
    scheduler.on_new_request(heartbeat_request())
    scheduler.on_new_request(heartbeat_request(request_id="second", remote_port=6001))
    scheduler.on_new_request(heartbeat_request(request_id="touch-first"))
    scheduler.on_new_request(heartbeat_request(request_id="third", remote_port=6002))

    assert len(scheduler._validated_producer_leases) == 2
    assert ("127.0.0.1", 6000) in scheduler._validated_producer_leases
    assert ("127.0.0.1", 6001) not in scheduler._validated_producer_leases
    assert validate.call_count == 3

    scheduler.on_new_request(heartbeat_request(request_id="second-again", remote_port=6001))
    assert validate.call_count == 4
    assert len(scheduler._validated_producer_leases) == 2


@pytest.mark.parametrize(
    "overrides", [{"remote_engine_id": "restarted-p"}, {"remote_host": "127.0.0.2"}, {"remote_port": 6001}]
)
def test_new_producer_instance_or_endpoint_is_validated(monkeypatch, overrides) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    validate = MagicMock(wraps=scheduler._validate_remote_lease_duration)
    monkeypatch.setattr(scheduler, "_validate_remote_lease_duration", validate)

    scheduler.on_new_request(heartbeat_request())
    scheduler.on_new_request(heartbeat_request(request_id="second-request-d", **overrides))

    assert validate.call_count == 2
    assert "second-request-d" in scheduler._heartbeat_thread.requests


@pytest.mark.parametrize("remote_duration", [6, 120, None, 30.0, "30", [30]])
def test_changed_or_invalid_duration_cannot_reuse_cached_validation(remote_duration) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler.on_new_request(heartbeat_request())
    changed = heartbeat_request(request_id="second-request-d", remote_kv_lease_duration=remote_duration)

    with pytest.raises(ValueError, match="kv_lease_duration"):
        scheduler.on_new_request(changed)

    assert "second-request-d" not in scheduler._heartbeat_thread.requests
    assert scheduler._validated_producer_leases == {("127.0.0.1", 6000): ("engine-p", 30)}


def test_failed_lease_validation_is_not_cached(monkeypatch) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    validate = MagicMock(wraps=scheduler._validate_remote_lease_duration)
    monkeypatch.setattr(scheduler, "_validate_remote_lease_duration", validate)
    request = heartbeat_request(remote_kv_lease_duration=6)

    for _ in range(2):
        with pytest.raises(ValueError, match="kv_lease_duration mismatch"):
            scheduler.on_new_request(request)

    assert validate.call_count == 2
    assert not scheduler._validated_producer_leases
    assert not scheduler._heartbeat_thread.requests


def test_shutdown_clears_validated_producer_leases() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler.on_new_request(heartbeat_request())

    scheduler.shutdown()

    assert not scheduler._validated_producer_leases


def test_lease_configuration_is_checked_for_each_producer() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler.on_new_request(heartbeat_request())
    other_request = heartbeat_request(
        request_id="other-request-d",
        remote_engine_id="other-engine-p",
        remote_host="127.0.0.2",
        remote_kv_lease_duration=6,
    )

    with pytest.raises(ValueError, match="kv_lease_duration mismatch"):
        scheduler.on_new_request(other_request)

    assert scheduler._heartbeat_thread.requests == {"request-d": ("127.0.0.1", 6000, "request-p")}


@pytest.mark.parametrize(
    "params", [{"do_remote_prefill": False}, {"remote_block_ids": ()}, {"remote_block_ids": ([],)}]
)
def test_requests_without_remote_kv_do_not_require_producer_lease_configuration(params) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    request = heartbeat_request(**params)
    del request.kv_transfer_params["remote_kv_lease_duration"]

    scheduler.on_new_request(request)

    assert not scheduler._heartbeat_thread.requests


def test_heartbeat_tracks_waiting_request_until_aggregated_receive() -> None:
    scheduler = make_pull_scheduler()
    heartbeat = MooncakeHeartbeatThread(5)
    scheduler._heartbeat_thread = heartbeat
    scheduler._recving_thread = MagicMock()
    request = heartbeat_request()
    scheduler.on_new_request(request)
    assert heartbeat.requests == {"request-d": ("127.0.0.1", 6000, "request-p")}
    assert not scheduler._reqs_need_recv  # No allocation is needed to register.
    scheduler.update_state_after_alloc(request, make_blocks(), 16)
    scheduler.build_connector_meta(MagicMock())
    assert "request-d" in heartbeat.requests
    scheduler.update_connector_output(SimpleNamespace(finished_recving={"request-d"}, failed_recving=set()))
    assert not heartbeat.requests
    scheduler._recving_thread.add_request.assert_called_once_with("127.0.0.1", 6000, "request-p")


@pytest.mark.parametrize("params", [{"do_remote_prefill": False}, {"remote_block_ids": ()}, {"remote_port": None}])
def test_heartbeat_ignores_requests_without_remote_kv(params) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    request = heartbeat_request(**params)
    if params.get("remote_port", 1) is None:
        del request.kv_transfer_params["remote_port"]
    scheduler.on_new_request(request)
    assert not scheduler._heartbeat_thread.requests


def test_local_prefix_hit_stops_heartbeat() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler._recving_thread = MagicMock()
    request = heartbeat_request()
    scheduler.on_new_request(request)
    scheduler.update_state_after_alloc(request, make_blocks(), 0)
    assert not scheduler._heartbeat_thread.requests
    scheduler._recving_thread.add_request.assert_called_once()


def test_heartbeat_registration_starts_at_scheduler_admission_and_is_idempotent() -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    request = heartbeat_request()
    assert not scheduler._heartbeat_thread.requests
    scheduler.on_new_request(request)
    assert scheduler._heartbeat_thread.requests == {"request-d": ("127.0.0.1", 6000, "request-p")}
    assert not scheduler._reqs_recv_info and not scheduler._reqs_need_recv
    snapshot = dict(scheduler._heartbeat_thread.requests)
    scheduler.on_new_request(request)
    assert scheduler._heartbeat_thread.requests == snapshot


@pytest.mark.parametrize("in_flight", [False, True])
def test_abort_only_releases_remote_kv_after_read_is_safe(in_flight: bool) -> None:
    scheduler = make_pull_scheduler()
    scheduler._heartbeat_thread = MooncakeHeartbeatThread(5)
    scheduler._recving_thread = MagicMock()
    request = heartbeat_request()
    scheduler.on_new_request(request)
    if in_flight:
        scheduler.update_state_after_alloc(request, make_blocks(), 16)
    request.status = RequestStatus.FINISHED_ABORTED
    scheduler.request_finished(request, ())
    scheduler.request_finished(request, ())  # Repeated completion must not send another DONE.
    assert request.kv_transfer_params["do_remote_prefill"] is False
    assert bool(scheduler._heartbeat_thread.requests) == in_flight
    if in_flight:
        scheduler._recving_thread.add_request.assert_not_called()
    else:
        scheduler._recving_thread.add_request.assert_called_once()


def test_lease_renewal_preserves_initial_deadline_and_reaps_both_queues(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    thread = make_sending_thread()
    thread.add_delayed_request("older")  # initial expiry 30
    clock.return_value = 5.0
    thread.add_delayed_request("newer")  # initial expiry 35
    thread._handle_heartbeat(("older", "unknown"))
    assert thread.delayed_free_requests["older"] == 30.0
    clock.return_value = 15.0
    thread._handle_heartbeat(("older",))  # renewed expiry 35
    assert thread.renewed_requests["older"] == 35.0
    clock.return_value = 25.0
    thread._handle_heartbeat(("older",))  # renewed expiry 45
    clock.return_value = 35.0
    assert thread.get_and_clear_finished_requests() == {"newer"}
    assert thread.renewed_requests == {"older": 45.0}
    clock.return_value = 45.0
    thread._handle_heartbeat(("older",))  # expired even if not yet reaped
    assert thread.get_and_clear_finished_requests() == {"older"}
    thread._handle_heartbeat(("older",))
    assert not thread.renewed_requests and not thread.delayed_free_requests


def test_heartbeat_logs_batch_outcomes_outside_state_lock(monkeypatch) -> None:
    thread = make_sending_thread()
    thread.delayed_free_requests.update(expired=10.0, extend=20.0, unchanged=40.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: 10.0)
    messages = []

    def record(message, *args):
        assert not thread.state_lock.locked()
        messages.append(message % args)

    logger = MagicMock()
    logger.debug.side_effect = record
    logger.warning.side_effect = record
    monkeypatch.setattr(pull_scheduler, "logger", logger)
    thread._handle_heartbeat(("extend", "unchanged", "expired", "missing"))

    assert messages == [
        "MooncakeHeartbeat event=process engine_id=engine-p received=4 extended=1 unchanged=1 expired=1 unknown=1",
        "Force freed expired Mooncake request expired after KV lease expired; "
        "coordinator retries may also leave KV from an earlier attempt pending cleanup until lease expiry; "
        "MooncakeHeartbeat event=lease_finish engine_id=engine-p request_id=expired "
        "reason=expired expired_by_s=0.000 action=queued_for_release",
    ]
    assert thread.renewed_requests == {"extend": 30.0}
    assert thread.delayed_free_requests == {"unchanged": 40.0}
    assert thread.get_and_clear_finished_requests() == {"expired"}
    assert len(messages) == 2  # Reaping must not log the same expiry twice.
    logger.warning.assert_called_once()  # Only expiry warns; an unknown heartbeat does not.
    logger.error.assert_not_called()
    thread._handle_heartbeat(())
    assert messages[-1].endswith("received=0 extended=0 unchanged=0 expired=0 unknown=0")


@pytest.mark.parametrize("finish", ["done", "heartbeat", "scan"])
@pytest.mark.parametrize("renewed", [False, True])
def test_lease_finish_logs_once_outside_state_lock(monkeypatch, finish, renewed) -> None:
    thread = make_sending_thread()
    leases = thread.renewed_requests if renewed else thread.delayed_free_requests
    leases["request"] = 30.0
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: 30.5)
    messages = []

    def record(message, *args):
        assert not thread.state_lock.locked()
        messages.append(message % args)

    logger = MagicMock()
    for level in (logger.debug, logger.error, logger.warning):
        level.side_effect = record
    monkeypatch.setattr(pull_scheduler, "logger", logger)

    if finish == "done":
        thread._handle_finished_request("request")
    elif finish == "heartbeat":
        thread._handle_heartbeat(("request",))
    assert thread.get_and_clear_finished_requests() == {"request"}
    thread._handle_finished_request("request")
    thread._handle_heartbeat(("request",))
    assert thread.get_and_clear_finished_requests() == set()
    assert not thread.delayed_free_requests and not thread.renewed_requests

    ends = [message for message in messages if "event=lease_finish" in message]
    reason = "reason=done" if finish == "done" else "reason=expired expired_by_s=0.500"
    prefix = (
        ""
        if finish == "done"
        else "Force freed expired Mooncake request request after KV lease expired; "
        "coordinator retries may also leave KV from an earlier attempt pending cleanup until lease expiry; "
    )
    assert ends == [
        f"{prefix}MooncakeHeartbeat event=lease_finish engine_id=engine-p "
        f"request_id=request {reason} action=queued_for_release"
    ]
    logger.error.assert_not_called()
    # The duplicate DONE warns in every case; expiry adds one warning.
    assert logger.warning.call_count == (1 if finish == "done" else 2)


def test_heartbeat_logs_only_successfully_sent_batches(monkeypatch) -> None:
    heartbeat = MooncakeHeartbeatThread(20)
    for index in range(513):
        heartbeat.add_request(str(index), "127.0.0.1", 6000, f"remote-{index}")
    context = MagicMock()
    socket = MagicMock()
    poller = MagicMock()
    socket.recv.return_value = ACK_MSG
    sent = []
    messages: list[str] = []

    def send(payload, **kwargs):
        if socket.send.call_count == 1:
            raise zmq.Again()  # type: ignore[attr-defined]
        sent.append(msgspec.msgpack.decode(payload))
        if len(sent) == 2:
            heartbeat.stop_event.set()

    def record(message, *args):
        assert not heartbeat.state_lock.locked()
        assert len(sent) == len(messages) + 1
        messages.append(message % args)

    socket.send.side_effect = send
    logger = MagicMock()
    logger.debug.side_effect = record
    monkeypatch.setattr(heartbeat_module, "logger", logger)
    monkeypatch.setattr(heartbeat_module.zmq, "Context", lambda: context)
    monkeypatch.setattr(heartbeat_module.zmq, "Poller", lambda: poller)
    monkeypatch.setattr(heartbeat_module, "make_zmq_socket", lambda *args, **kwargs: socket)
    monkeypatch.setattr(heartbeat_module.time, "monotonic", lambda: 10.0)
    # Bound the loop if a regression prevents a batch from being sent.
    poller.poll.side_effect = [None, None, None, RuntimeError("heartbeat did not drain its batches")]
    heartbeat.run()

    assert [len(message[1]) for message in sent] == [512, 1]
    assert {req for _, ids in sent for req in ids} == {f"remote-{index}" for index in range(513)}
    assert messages == [
        "MooncakeHeartbeat event=send producer=127.0.0.1:6000 request_count=512",
        "MooncakeHeartbeat event=send producer=127.0.0.1:6000 request_count=1",
    ]
    assert socket.send.call_count == 3
    socket.recv.assert_called_once()
    logger.warning.assert_not_called()
    logger.exception.assert_not_called()


def test_shorter_renewed_lease_is_not_blocked_by_new_initial_lease(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    thread = make_sending_thread()
    thread.add_delayed_request("renewed")
    clock.return_value = 15.0
    thread.add_delayed_request("initial")  # expiry 45
    thread._handle_heartbeat(("renewed",))  # expiry 35
    clock.return_value = 35.0
    assert thread.get_and_clear_finished_requests() == {"renewed"}
    assert "initial" in thread.delayed_free_requests


def test_done_and_late_heartbeat_complete_only_once(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    thread = make_sending_thread()
    thread.add_delayed_request("request")
    clock.return_value = 15.0
    thread._handle_heartbeat(("request",))
    thread._handle_finished_request("request")
    thread._handle_heartbeat(("request", "missing"))
    thread._handle_finished_request("request")
    assert thread.get_and_clear_finished_requests() == {"request"}
    assert thread.get_and_clear_finished_requests() == set()
    assert not thread.renewed_requests


def test_control_loop_accepts_heartbeat_without_completing_transfer(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
    thread = make_sending_thread()
    thread.add_delayed_request("request")
    clock.return_value = 15.0
    sock = MagicMock()
    sock.recv_multipart.side_effect = [
        [b"decoder", b"", msgspec.msgpack.encode((HEARTBEAT_MSG, ("request",)))],
        KeyboardInterrupt(),
    ]
    with pytest.raises(KeyboardInterrupt):
        thread._run_busy_loop(sock)
    sock.send_multipart.assert_called_once_with((b"decoder", b"", ACK_MSG))
    assert thread.get_and_clear_finished_requests() == set()
    assert thread.renewed_requests["request"] == 35.0


def test_heartbeat_thread_renews_without_scheduler_steps_and_isolates_dead_peer() -> None:
    # Real control messages, without ever scheduling or running a model.
    stop = threading.Event()
    received = threading.Event()
    second = threading.Event()
    with zmq.Context() as context:  # type: ignore[attr-defined]
        router = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        port = router.bind_to_random_port("tcp://127.0.0.1")
        router.setsockopt(zmq.RCVTIMEO, 100)  # type: ignore[attr-defined]
        seen = []

        def serve():
            try:
                while not stop.is_set():
                    try:
                        frames = router.recv_multipart()
                    except zmq.Again:  # type: ignore[attr-defined]
                        continue
                    message = msgspec.msgpack.decode(frames[-1])
                    seen.append(message)
                    router.send_multipart((frames[0], b"", ACK_MSG))
                    (received if len(seen) == 1 else second).set()
            finally:
                router.close(linger=0)

        server = threading.Thread(target=serve)
        server.start()
        heartbeat = MooncakeHeartbeatThread(0.1)
        heartbeat.add_request("dead", "127.0.0.1", 1, "dead-request")
        heartbeat.add_request("local", "127.0.0.1", port, "remote")
        heartbeat.start()
        try:
            assert received.wait(3)
            assert second.wait(3)
            assert all(message == [HEARTBEAT_MSG, ["remote"]] for message in seen)
            assert heartbeat.remove_request("local") == ("127.0.0.1", port, "remote")
        finally:
            heartbeat.shutdown()
            stop.set()
            server.join(3)
        assert not heartbeat.is_alive()
        assert not heartbeat.requests


@pytest.mark.parametrize("duration", [0, 5, -1, 6.0, True, "30"])
def test_invalid_lease_configuration_fails_before_starting_threads(monkeypatch, duration) -> None:
    config = SimpleNamespace(get_from_extra_config=lambda key, default: duration)
    monkeypatch.setattr(
        MooncakeBaseConnectorScheduler, "__init__", lambda self, *args: setattr(self, "kv_transfer_config", config)
    )
    with pytest.raises(ValueError, match="kv_lease_duration"):
        MooncakePullConnectorScheduler(MagicMock(), "engine", MagicMock())


def test_heartbeat_batches_large_groups_and_reconnects_after_bad_ack(monkeypatch) -> None:
    monkeypatch.setattr(heartbeat_module, "HEARTBEAT_ACK_TIMEOUT", 0.05)
    stop = threading.Event()
    received_all = threading.Event()
    with zmq.Context() as context:  # type: ignore[attr-defined]
        router = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        port = router.bind_to_random_port("tcp://127.0.0.1")
        router.setsockopt(zmq.RCVTIMEO, 100)  # type: ignore[attr-defined]
        seen = set()
        batch_sizes = []
        identities = set()

        def serve():
            first = True
            try:
                while not stop.is_set():
                    try:
                        frames = router.recv_multipart()
                    except zmq.Again:  # type: ignore[attr-defined]
                        continue
                    identities.add(frames[0])
                    _, ids = msgspec.msgpack.decode(frames[-1])
                    if not first:
                        seen.update(ids)
                        batch_sizes.append(len(ids))
                    router.send_multipart((frames[0], b"", b"bad-ACK" if first else ACK_MSG))
                    first = False
                    if len(seen) == 1025:
                        received_all.set()
            finally:
                router.close(linger=0)

        server = threading.Thread(target=serve)
        server.start()
        heartbeat = MooncakeHeartbeatThread(0.1)
        for index in range(1025):
            heartbeat.add_request(str(index), "127.0.0.1", port, "remote-" + str(index))
        heartbeat.start()
        try:
            assert received_all.wait(5)
            assert max(batch_sizes) <= 512
            assert len(identities) >= 2
        finally:
            heartbeat.shutdown()
            stop.set()
            server.join(3)


def test_slow_heartbeat_acks_do_not_starve_tail_or_retain_removed_requests() -> None:
    stop = threading.Event()
    received_all = threading.Event()
    received_new = threading.Event()
    with zmq.Context() as context:  # type: ignore[attr-defined]
        router = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        port = router.bind_to_random_port("tcp://127.0.0.1")
        router.setsockopt(zmq.RCVTIMEO, 100)  # type: ignore[attr-defined]
        seen = set()
        batch_sizes = []
        new_snapshot_batches = []

        def serve():
            refreshed = False
            try:
                while not stop.is_set():
                    try:
                        frames = router.recv_multipart()
                    except zmq.Again:  # type: ignore[attr-defined]
                        continue
                    _, ids = msgspec.msgpack.decode(frames[-1])
                    seen.update(ids)
                    batch_sizes.append(len(ids))
                    if len(seen) >= 1025:
                        received_all.set()
                    if "new-remote" in ids:
                        refreshed = True
                        received_new.set()
                    if refreshed:
                        new_snapshot_batches.append(ids)
                    # Cross a refresh interval while each ACK is outstanding.
                    stop.wait(0.08)
                    router.send_multipart((frames[0], b"", ACK_MSG))
            finally:
                router.close(linger=0)

        server = threading.Thread(target=serve)
        server.start()
        heartbeat = MooncakeHeartbeatThread(0.05)
        for index in range(1025):
            heartbeat.add_request(str(index), "127.0.0.1", port, "remote-" + str(index))
        heartbeat.start()
        try:
            assert received_all.wait(3), "unsent tail must survive heartbeat refreshes"
            heartbeat.remove_request("0")
            heartbeat.add_request("new", "127.0.0.1", port, "new-remote")
            assert received_new.wait(3), "new requests must enter the next snapshot"
            assert max(batch_sizes) <= 512
            assert all("remote-0" not in ids for ids in new_snapshot_batches)
            assert heartbeat.is_alive()
        finally:
            heartbeat.shutdown()
            stop.set()
            server.join(3)
        assert not server.is_alive()


@pytest.mark.parametrize("failure_stage", ["create", "configure"])
def test_heartbeat_connection_failure_is_isolated_and_closes_partial_socket(monkeypatch, failure_stage) -> None:
    stop = threading.Event()
    received_twice = threading.Event()
    original_make_socket = heartbeat_module.make_zmq_socket
    failed_socket = MagicMock()
    failed_socket.setsockopt.side_effect = RuntimeError("socket configuration failed")

    def make_socket(context, path, *args, **kwargs):
        if path.endswith(":1"):
            if failure_stage == "create":
                raise ValueError("invalid heartbeat endpoint")
            return failed_socket
        return original_make_socket(context, path, *args, **kwargs)

    monkeypatch.setattr(heartbeat_module, "make_zmq_socket", make_socket)
    with zmq.Context() as context:  # type: ignore[attr-defined]
        router = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        port = router.bind_to_random_port("tcp://127.0.0.1")
        router.setsockopt(zmq.RCVTIMEO, 100)  # type: ignore[attr-defined]
        seen = []

        def serve():
            try:
                while not stop.is_set():
                    try:
                        frames = router.recv_multipart()
                    except zmq.Again:  # type: ignore[attr-defined]
                        continue
                    seen.append(msgspec.msgpack.decode(frames[-1]))
                    router.send_multipart((frames[0], b"", ACK_MSG))
                    if len(seen) >= 2:
                        received_twice.set()
            finally:
                router.close(linger=0)

        server = threading.Thread(target=serve)
        server.start()
        heartbeat = MooncakeHeartbeatThread(0.05)
        heartbeat.add_request("bad", "127.0.0.1", 1, "bad-remote")
        heartbeat.add_request("good", "127.0.0.1", port, "good-remote")
        heartbeat.start()
        try:
            assert received_twice.wait(3), "a failed connection must not stop other producers"
            assert heartbeat.is_alive()
            assert all(message == [HEARTBEAT_MSG, ["good-remote"]] for message in seen)
            if failure_stage == "configure":
                failed_socket.close.assert_any_call(linger=0)
            else:
                failed_socket.close.assert_not_called()
        finally:
            heartbeat.shutdown()
            stop.set()
            server.join(3)
        assert not server.is_alive()


def test_request_finished_registers_monotonic_lease(monkeypatch) -> None:
    monkeypatch.setattr(pull_scheduler.time, "time", lambda: 1000.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: 10.0)
    scheduler = make_pull_scheduler()
    scheduler._sending_thread = make_sending_thread()
    request = make_request(
        request_id="request-p",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params={"do_remote_decode": True},
        output_token_ids=[123],
    )
    delay_free, params = scheduler.request_finished(request, ([10, 11, 12],))
    assert delay_free and params is not None
    assert scheduler._reqs_need_send["request-p"] == 10.0
    assert scheduler._sending_thread.delayed_free_requests["request-p"] == 40.0


def test_producer_passes_lease_duration_to_control_thread(monkeypatch) -> None:
    scheduler = make_pull_scheduler()
    scheduler.kv_transfer_config = SimpleNamespace(is_kv_producer=True)
    scheduler.tp_size = scheduler.pp_size = 1
    factory = MagicMock()
    factory.return_value.start.side_effect = lambda: factory.call_args.args[9].set()
    monkeypatch.setattr(pull_scheduler, "MooncakeSchedulerSendingThread", factory)
    scheduler.set_xfer_handshake_metadata_from_workers({0: make_transfer_metadata()})
    assert factory.call_args.kwargs["kv_lease_duration"] == 30


@pytest.mark.parametrize("extra, duration, interval", [({}, 120, 20), ({"kv_lease_duration": 60}, 60, 10)])
def test_consumer_always_starts_heartbeat_with_configured_interval(monkeypatch, extra, duration, interval) -> None:
    config = SimpleNamespace(
        kv_role="kv_consumer",
        is_kv_consumer=True,
        get_from_extra_config=extra.get,
    )

    def init_base(self, vllm_config, engine_id, kv_cache_config):
        self.kv_transfer_config = config
        self.engine_id = engine_id
        self.ascend_config = SimpleNamespace(sparse_kv_offload_config=None)

    monkeypatch.setattr(MooncakeBaseConnectorScheduler, "__init__", init_base)
    logger = MagicMock()
    monkeypatch.setattr(pull_scheduler, "logger", logger)
    receiver = MagicMock()

    def create_receiver(ready):
        ready.set()
        return receiver

    monkeypatch.setattr(pull_scheduler, "MooncakeSchedulerRecvingThread", create_receiver)
    heartbeat = MagicMock()
    monkeypatch.setattr(pull_scheduler, "MooncakeHeartbeatThread", heartbeat)
    scheduler = MooncakePullConnectorScheduler(MagicMock(), "engine", MagicMock())
    logger.debug.assert_called_once()
    message, *args = logger.debug.call_args.args
    assert message % tuple(args) == (
        "MooncakeHeartbeat event=config engine_id=engine kv_role=kv_consumer "
        f"initial_lease_s={duration} renewal_window_s={duration * 2 // 3} heartbeat_interval_s={interval}"
    )
    assert scheduler._kv_lease_duration == duration
    assert isinstance(scheduler._validated_producer_leases, TTLCache)
    assert scheduler._validated_producer_leases.ttl == 600
    assert scheduler._validated_producer_leases.maxsize == 1024
    heartbeat.assert_called_once_with(interval)
    heartbeat.return_value.start.assert_called_once()
    scheduler.shutdown()
    heartbeat.return_value.shutdown.assert_called_once()


def test_default_producer_lease_lasts_120_seconds_and_renews_for_80(monkeypatch) -> None:
    clock = MagicMock(return_value=0.0)
    monkeypatch.setattr(pull_scheduler.time, "monotonic", clock)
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
    )
    thread.add_delayed_request("initial")
    thread.add_delayed_request("renewed")
    clock.return_value = 60.0
    thread._handle_heartbeat(("renewed",))
    clock.return_value = 119.0
    assert thread.get_and_clear_finished_requests() == set()
    clock.return_value = 120.0
    assert thread.get_and_clear_finished_requests() == {"initial"}
    clock.return_value = 139.0
    assert thread.get_and_clear_finished_requests() == set()
    clock.return_value = 140.0
    assert thread.get_and_clear_finished_requests() == {"renewed"}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_endpoints": 0}, "max_endpoints"),
        ({"max_endpoints": True}, "max_endpoints"),
        ({"idle_ttl": 0}, "idle_ttl"),
        ({"idle_ttl": -5.0}, "idle_ttl"),
        ({"idle_ttl": float("nan")}, "idle_ttl"),
        ({"idle_ttl": float("inf")}, "idle_ttl"),
        ({"idle_ttl": float("-inf")}, "idle_ttl"),
        ({"idle_ttl": True}, "idle_ttl"),
        ({"sweep_interval": 0}, "sweep_interval"),
        ({"sweep_interval": float("nan")}, "sweep_interval"),
        ({"sweep_interval": float("inf")}, "sweep_interval"),
        ({"sweep_interval": float("-inf")}, "sweep_interval"),
        ({"sweep_interval": True}, "sweep_interval"),
    ],
)
def test_recving_thread_validates_socket_pool_limits(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MooncakeSchedulerRecvingThread(threading.Event(), **kwargs)


def test_recving_thread_lru_bounds_sockets_across_producer_churn_and_preserves_hot_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: now)
    created_sockets: list[MagicMock] = []

    def make_socket(**kwargs: Any) -> MagicMock:
        sock = MagicMock(name=f"sock-{len(created_sockets)}")
        created_sockets.append(sock)
        return sock

    context = MagicMock()
    monkeypatch.setattr(pull_scheduler.zmq, "Context", MagicMock(return_value=context))
    monkeypatch.setattr(pull_scheduler, "make_zmq_socket", make_socket)
    monkeypatch.setattr(pull_scheduler, "ensure_zmq_send", MagicMock())
    monkeypatch.setattr(pull_scheduler, "ensure_zmq_recv", MagicMock(return_value=ACK_MSG))

    thread = MooncakeSchedulerRecvingThread(threading.Event(), max_endpoints=4, idle_ttl=300.0)
    hot_host, hot_port = "10.0.0.1", 6000
    hot_path = f"tcp://{hot_host}:{hot_port}"

    thread._send_done_recving(hot_host, hot_port, "req-hot-0")
    hot_sock = created_sockets[0]

    for idx in range(1, 501):
        now += 0.1
        thread._send_done_recving(f"10.1.{idx // 256}.{idx % 256}", 6000, f"req-churn-{idx}")
        assert len(thread.remote_sockets) <= 4
        if idx % 3 == 0:
            now += 0.05
            thread._send_done_recving(hot_host, hot_port, f"req-hot-{idx}")

    assert hot_path in thread.remote_sockets
    assert list(thread.remote_sockets[hot_path]) == [hot_sock]
    hot_sock.close.assert_not_called()
    assert len(thread.remote_sockets) == 4
    assert set(thread._remote_socket_last_used) == set(thread.remote_sockets)

    cached_sockets = {sock for sockets in thread.remote_sockets.values() for sock in sockets}
    assert len(cached_sockets) == 4
    for sock in created_sockets:
        if sock in cached_sockets:
            sock.close.assert_not_called()
        else:
            sock.close.assert_called_once_with(linger=0)


def test_recving_thread_multi_socket_borrow_refreshes_lru_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: now)

    thread = MooncakeSchedulerRecvingThread(threading.Event(), max_endpoints=2, idle_ttl=300.0)
    s1a, s1b, s2, s3 = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    p1, p2, p3 = "tcp://10.0.0.1:6000", "tcp://10.0.0.2:6000", "tcp://10.0.0.3:6000"

    thread._return_remote_socket(p1, s1a)
    thread._return_remote_socket(p1, s1b)
    now = 10.0
    thread._return_remote_socket(p2, s2)

    # Borrowing one socket from p1 must move p1 to MRU and refresh its timestamp.
    now = 20.0
    assert thread._get_remote_socket(p1) is s1a
    assert list(thread.remote_sockets) == [p2, p1]
    assert thread._remote_socket_last_used[p1] == 20.0

    # Adding a third endpoint must evict the colder p2, not the refreshed p1.
    now = 30.0
    thread._return_remote_socket(p3, s3)
    assert list(thread.remote_sockets) == [p1, p3]
    s2.close.assert_called_once_with(linger=0)
    s1b.close.assert_not_called()
    s3.close.assert_not_called()


def test_recving_thread_does_not_reuse_expired_socket_on_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: now)
    s1, s2 = MagicMock(), MagicMock()
    monkeypatch.setattr(pull_scheduler.zmq, "Context", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(pull_scheduler, "make_zmq_socket", MagicMock(side_effect=[s1, s2]))

    thread = MooncakeSchedulerRecvingThread(threading.Event(), max_endpoints=4, idle_ttl=60.0)
    path = "tcp://10.0.0.1:6000"

    assert thread._get_remote_socket(path) is s1
    thread._return_remote_socket(path, s1)

    now = 60.0
    borrowed = thread._get_remote_socket(path)
    assert borrowed is s2
    s1.close.assert_called_once_with(linger=0)
    s2.close.assert_not_called()
    assert not thread.remote_sockets


def test_recving_thread_evicts_expired_sockets_on_queue_idle_in_owner_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 10.0
    monkeypatch.setattr(pull_scheduler.time, "monotonic", lambda: now)

    s1_closed = threading.Event()
    s2_closed = threading.Event()
    close_threads: dict[str, list[int]] = {"s1": [], "s2": []}

    s1 = MagicMock(name="s1")
    s2 = MagicMock(name="s2")

    def make_close_hook(label: str, event: threading.Event):
        def _close(**kwargs: Any) -> None:
            close_threads[label].append(threading.get_ident())
            event.set()

        return _close

    s1.close.side_effect = make_close_hook("s1", s1_closed)
    s2.close.side_effect = make_close_hook("s2", s2_closed)

    context = MagicMock()
    monkeypatch.setattr(pull_scheduler.zmq, "Context", MagicMock(return_value=context))
    monkeypatch.setattr(pull_scheduler, "make_zmq_socket", MagicMock(side_effect=[s1, s2]))
    monkeypatch.setattr(pull_scheduler, "ensure_zmq_send", MagicMock())
    monkeypatch.setattr(pull_scheduler, "ensure_zmq_recv", MagicMock(return_value=ACK_MSG))

    thread = MooncakeSchedulerRecvingThread(
        threading.Event(),
        max_endpoints=8,
        idle_ttl=300.0,
        sweep_interval=0.02,
    )
    thread.start()
    try:
        assert thread.ready_event.wait(timeout=5)

        thread.add_request("10.0.0.1", 6000, "req-1")
        thread.request_queue.join()
        now = 200.0
        thread.add_request("10.0.0.2", 6000, "req-2")
        thread.request_queue.join()

        # Expire only the older endpoint (idle 305s >= 300s) while keeping the fresher one (idle 115s).
        now = 315.0
        assert s1_closed.wait(timeout=5)
        s1.close.assert_called_once_with(linger=0)
        assert close_threads["s1"] == [thread.ident]
        assert not s2_closed.is_set()
        with thread.remote_sockets_lock:
            assert list(thread.remote_sockets) == ["tcp://10.0.0.2:6000"]

        # Advance past the second endpoint's idle TTL; queue idle sweep should reclaim it too.
        now = 505.0
        assert s2_closed.wait(timeout=5)
        s2.close.assert_called_once_with(linger=0)
        assert close_threads["s2"] == [thread.ident]
        with thread.remote_sockets_lock:
            assert not thread.remote_sockets
            assert not thread._remote_socket_last_used
    finally:
        thread.shutdown()

    context.destroy.assert_called_once_with(linger=0)
    assert not thread.is_alive()
