# SPDX-License-Identifier: Apache-2.0

import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import msgspec
import pytest
import torch
import zmq
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    MooncakeBaseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeTransferMetadataGroups,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    ACK_MSG,
    DONE_RECVING_MSG,
    MooncakePullConnectorScheduler,
    MooncakeSchedulerRecvingThread,
    MooncakeSchedulerSendingThread,
)

from .helpers import (
    make_blocks,
    make_circular_spec,
    make_full_spec,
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
    )


def make_pull_scheduler() -> MooncakePullConnectorScheduler:
    scheduler = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    scheduler.need_truncate = False
    scheduler.num_speculative_tokens = 0
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    scheduler.group_block_size = [16]
    scheduler.group_unique_specs = [[make_full_spec()]]
    scheduler.engine_id = "engine-p"
    scheduler.side_channel_host = "10.0.0.10"
    scheduler.side_channel_port = 6000
    scheduler._reqs_need_recv = {}
    scheduler._reqs_need_send = {}
    scheduler._reqs_in_batch = set()
    scheduler._reqs_recv_info = {}
    scheduler._sending_thread = None
    scheduler._recving_thread = None
    return scheduler


@pytest.mark.parametrize(
    "compressed,mode,model_type,expected",
    [
        (False, "C8", "kimi_linear", True),
        (False, "C16", "kimi_linear", True),
        (True, "C8", "kimi_linear", True),
        (False, "C8", "other", True),
    ],
)
def test_stateful_handoff_preserves_penultimate_prompt_boundary(compressed, mode, model_type, expected):
    scheduler = make_pull_scheduler()
    scheduler._kimi_c8_enabled = True
    scheduler.ascend_config.mla_cache_mode = mode
    hf = SimpleNamespace(model_type=model_type)
    if compressed:
        hf.compress_ratios = [1, 4]
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf, hf_text_config=hf))
    scheduler.group_unique_specs = [[make_full_spec()], [make_mamba_spec()]]
    scheduler.need_truncate = scheduler._needs_prefill_token_truncation()
    assert scheduler.need_truncate is expected
    request = make_request(kv_transfer_params={"do_remote_decode": True})
    scheduler.on_new_request(request)
    assert request.num_prompt_tokens == (31 if expected else 32)
    assert scheduler._state_prefill_token_count(32) == (31 if expected else 32)


def test_remote_prefix_claim_cannot_exceed_producer_token_count():
    scheduler = make_pull_scheduler()
    scheduler._kimi_c8_enabled = True
    request = make_request(kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": 29})
    count, asynchronous = scheduler.get_num_new_matched_tokens(request, 16)
    assert (count, asynchronous) == (13, True)
    assert request.kv_transfer_params["num_computed_tokens"] == 16


@pytest.mark.parametrize("remote_tokens", [-1, "29", 29.5])
def test_remote_prefix_rejects_invalid_producer_token_count(remote_tokens):
    scheduler = make_pull_scheduler()
    scheduler._kimi_c8_enabled = True
    request = make_request(kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": remote_tokens})
    with pytest.raises(ValueError, match="non-negative integer"):
        scheduler.get_num_new_matched_tokens(request, 0)


def test_sending_thread_merges_tp_private_and_pp_common_metadata() -> None:
    first = make_transfer_metadata(te_rpc_port=9000, local_ip="10.0.0.1", base_addrs=[[1000]])
    second = make_transfer_metadata(te_rpc_port=9001, local_ip="10.0.0.2", base_addrs=[[2000]])

    thread = make_sending_thread({0: first, 1: second}, tp_size=2)
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

    assert decoded.use_kv_pp is False
    pp_metadata = decoded.metadata_by_pp_rank[0]
    assert pp_metadata.layer_names == first.layer_names
    assert pp_metadata.block_shapes == first.block_shapes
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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)

    assert decoded.use_kv_pp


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

    mismatched = replace(metadata, block_lens=[[256]], te_rpc_port=9001)
    with pytest.raises(ValueError, match="mismatch in.*block_lens"):
        make_sending_thread({0: metadata, 1: mismatched}, tp_size=2)


def test_sending_thread_handles_completion_once() -> None:
    thread = make_sending_thread()

    thread.add_delayed_request("normal", time.time())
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
    thread.add_delayed_request("unknown", time.time())
    assert thread.get_and_clear_finished_requests() == set()
    thread._handle_finished_request("unknown")
    assert thread.get_and_clear_finished_requests() == {"unknown"}


def test_sending_thread_acks_duplicate_and_unknown_completion() -> None:
    thread = make_sending_thread()
    thread.add_delayed_request("normal", time.time())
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
        thread.add_delayed_request(request_id, time.time())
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
    thread.add_delayed_request("expired", 10.0)
    monkeypatch.setattr(
        pull_scheduler.envs,
        "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT",
        5,
    )
    monkeypatch.setattr(
        pull_scheduler.time,
        "time",
        MagicMock(return_value=20.0),
    )

    assert thread.get_and_clear_finished_requests() == {"expired"}
    assert not thread.delayed_free_requests

    thread._handle_finished_request("expired")
    assert thread.get_and_clear_finished_requests() == set()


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
    scheduler.group_block_size = [16, 16]
    scheduler.group_unique_specs = [[make_full_spec()], [replace(make_mamba_spec(), num_speculative_blocks=2)]]

    result = scheduler._get_transfer_block_ids(
        ([10, 11, 12, 13], [20, 21, 22, 23]),
        prompt_len=17,
    )

    assert result == ([10, 11], [20, 21])


def test_base_scheduler_normalizes_aligned_mamba_state_block() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler._kimi_c8_enabled = True
    scheduler.pcp_size = 1
    scheduler.dcp_size = 1
    scheduler.num_speculative_tokens = 3
    scheduler.group_block_size = [16, 16]
    scheduler.group_unique_specs = [
        [make_full_spec()],
        [replace(make_mamba_spec(), mamba_cache_mode="align", num_speculative_blocks=3)],
    ]

    result = scheduler._get_transfer_block_ids(
        ([10, 11, 12], [20, 21, 22, 23, 24]),
        prompt_len=33,
    )

    assert result == ([10, 11, 12], [22])


def test_get_num_new_matched_tokens_records_local_prefix() -> None:
    scheduler = make_pull_scheduler()
    request = make_request(kv_transfer_params={"do_remote_prefill": True})

    count, is_async = scheduler.get_num_new_matched_tokens(request, num_computed_tokens=16)

    assert (count, is_async) == (16, True)
    assert request.kv_transfer_params["num_computed_tokens"] == 16


@pytest.mark.parametrize(("prompt_len", "remote_len", "expected"), [(1, 1, 0), (34, 31, 31), (34, 33, 33), (34, 34, 0)])
def test_kimi_k31_paired_handoff_uses_one_transfer_end(prompt_len: int, remote_len: int, expected: int) -> None:
    scheduler = make_pull_scheduler()
    scheduler.need_truncate = True
    scheduler._kimi_k31_paired_handoff = True
    request = make_request(
        prompt_token_ids=None,
        num_prompt_tokens=prompt_len,
        kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": remote_len},
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == (expected, bool(expected))


def test_kimi_k31_paired_handoff_publishes_the_positioned_aligned_checkpoint() -> None:
    scheduler = make_pull_scheduler()
    scheduler._kimi_k31_paired_handoff = True
    scheduler.dcp_size = 8
    scheduler.group_block_size = [768, 768]
    scheduler.group_unique_specs = [
        [make_full_spec(768)],
        [replace(make_mamba_spec(768), mamba_cache_mode="align")],
    ]
    ids = ([10, 11, 12], [0, 20, 21, 22])

    assert scheduler._get_transfer_block_ids(ids, prompt_len=1536) == ([10], [20])
    assert scheduler._get_transfer_block_ids(ids, prompt_len=1537) == ([10], [21])
    with pytest.raises(RuntimeError, match="checkpoint is missing"):
        scheduler._get_transfer_block_ids(ids, prompt_len=768)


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
    assert params["last_token_id"] == 123
    scheduler._sending_thread.add_delayed_request.assert_called_once()


@pytest.fixture
def k31_prefill():
    specs = [make_full_spec()] + [replace(make_mamba_spec(), mamba_cache_mode="align", num_speculative_blocks=3)] * 3
    cache = KVCacheConfig(64, [], [KVCacheGroupSpec([f"layer-{i}"], spec) for i, spec in enumerate(specs)])
    transfer = SimpleNamespace(kv_role="kv_producer", kv_connector="MooncakeConnectorV2", is_kv_producer=True)
    cache.kv_transfer_config = transfer
    init_none_hash(sha256)
    manager = KVCacheManager(cache, 256, 16, 16, enable_caching=True)
    pull = make_pull_scheduler()
    pull._kimi_k31_paired_handoff = True
    pull.group_unique_specs = [[spec] for spec in specs]
    pull.group_block_size = [16] * len(specs)
    pull._sending_thread = make_sending_thread()
    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    connector._vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"), dtype=torch.bfloat16),
        cache_config=SimpleNamespace(cache_dtype="auto", use_kda_recoverssm=False),
        speculative_config=SimpleNamespace(
            method="dspark", draft_model_config=SimpleNamespace(architectures=["Qwen3DSparkModel"])
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, prefill_context_parallel_size=1),
        use_v2_model_runner=True,
        kv_transfer_config=transfer,
    )
    connector.kv_cache_config = cache
    connector.connector_scheduler = pull
    connector.bind_kv_cache_manager(manager)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.vllm_config = connector._vllm_config
    scheduler.connector = connector
    scheduler.kv_cache_manager = manager
    scheduler.defer_block_free = False
    scheduler.ec_connector = None
    scheduler.encoder_cache_manager = MagicMock()
    scheduler._inflight_prefills = set()
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = None
    scheduler.requests = {}
    return scheduler


def make_finished_prefill(scheduler, length, request_id="request-p", expected_hit=0):
    request = Request(
        request_id,
        list(range(length)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    request.kv_transfer_params = {"do_remote_decode": True}
    scheduler.requests[request.request_id] = request
    manager = scheduler.kv_cache_manager
    manager.new_step_starts()
    hit_blocks, hit, _ = manager.get_computed_blocks(request)
    assert hit == expected_hit
    assert manager.allocate_slots(request, length - hit, hit, hit_blocks, num_lookahead_tokens=3) is not None
    request.num_computed_tokens = length
    request.append_output_token_ids(99)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    return request


@pytest.mark.parametrize("length", [32, 33])
@pytest.mark.parametrize("completion", ["done", "timeout"])
def test_k31_prefill_reuses_only_unpublished_scratch_before_send_completes(k31_prefill, length, completion):
    scheduler = k31_prefill
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    request = make_finished_prefill(scheduler, length)
    initial = manager.get_block_ids(request.request_id)
    scratch = {block for ids in initial[1:] for block in ids[-3:]}
    assert len(scratch) == 9
    free_before = pool.get_num_free_blocks()
    params, _ = scheduler._free_request(request)
    assert params["remote_block_ids"] == (initial[0][: (length + 15) // 16], *([ids[-4]] for ids in initial[1:]))
    assert pool.get_num_free_blocks() == free_before + 9
    reused = pool.get_new_blocks(9)
    assert {block.block_id for block in reused} == scratch
    assert all(pool.blocks[ids[-4]].ref_cnt == 1 for ids in initial[1:])

    # A second publication sees the same original checkpoint after the trim.
    assert scheduler._connector_finished(request) == (True, params)
    sender = scheduler.connector.connector_scheduler._sending_thread
    if completion == "done":
        sender._handle_finished_request(request.request_id)
        assert scheduler._connector_finished(request) == (True, params)
        assert request.request_id not in sender.delayed_free_requests
        sender._handle_finished_request(request.request_id)
    else:
        sender.delayed_free_requests[request.request_id] = 0
    scheduler._update_from_kv_xfer_finished(KVConnectorOutput())
    assert request.request_id not in scheduler.requests
    sender._handle_finished_request(request.request_id)
    scheduler._update_from_kv_xfer_finished(KVConnectorOutput())
    assert all(block.ref_cnt == 1 for block in reused)
    pool.free_blocks(reused)
    assert pool.get_num_free_blocks() == 63


def test_k31_prefill_reuses_hot_prefix_while_first_send_is_pending(k31_prefill):
    scheduler = k31_prefill
    first = make_finished_prefill(scheduler, 32)
    first_ids, _ = scheduler._free_request(first)
    second = make_finished_prefill(scheduler, 33, request_id="hot", expected_hit=32)
    second_ids, _ = scheduler._free_request(second)
    manager = scheduler.kv_cache_manager
    assert second_ids["remote_block_ids"][0][:2] == first_ids["remote_block_ids"][0]
    for old, new in zip(first_ids["remote_block_ids"][1:], second_ids["remote_block_ids"][1:]):
        assert old != new
        assert manager.block_pool.blocks[old[0]].ref_cnt >= 1
        assert manager.block_pool.blocks[new[0]].ref_cnt == 1
    sender = scheduler.connector.connector_scheduler._sending_thread
    for req in (first, second):
        sender._handle_finished_request(req.request_id)
        scheduler._update_from_kv_xfer_finished(KVConnectorOutput())
    assert manager.block_pool.get_num_free_blocks() == 63


@pytest.mark.parametrize("guard", ["in_flight", "multi_connector", "other_model", "abort", "shared", "published"])
def test_k31_prefill_preserves_blocks_for_other_readers(k31_prefill, guard):
    scheduler = k31_prefill
    manager = scheduler.kv_cache_manager
    request = make_finished_prefill(scheduler, 32)
    initial = manager.get_block_ids(request.request_id)
    if guard == "in_flight":
        request.num_in_flight_tokens = 1
    elif guard == "multi_connector":
        scheduler.connector.kv_cache_config.kv_transfer_config.kv_connector = "MultiConnector"
    elif guard == "other_model":
        scheduler.vllm_config.model_config.hf_config.model_type = "kimi_k3"
    elif guard == "abort":
        request.status = RequestStatus.FINISHED_ABORTED
    elif guard == "shared":
        manager.block_pool.touch([manager.block_pool.blocks[initial[1][-1]]])
    elif guard == "published":
        pull = scheduler.connector.connector_scheduler
        # Another transfer group explicitly lists this Mamba scratch ID.
        pull._get_transfer_block_ids = lambda ids, _: ([*ids[0], ids[1][-1]], *([row[-4]] for row in ids[1:]))
    params, _ = scheduler._free_request(request)
    if guard == "abort":
        assert params is None and request.request_id not in scheduler.requests
        assert manager.block_pool.get_num_free_blocks() == 63
        return
    remaining = manager.get_block_ids(request.request_id)
    assert remaining[1] == initial[1]
    if guard in ("shared", "published"):
        assert remaining[2:] == tuple(ids[:-3] for ids in initial[2:])
    else:
        assert remaining == initial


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
    scheduler.group_unique_specs = [[make_full_spec()]]
    assert scheduler._needs_prefill_token_truncation() is False

    scheduler.vllm_config.model_config.hf_config.compress_ratios = [2]
    assert scheduler._needs_prefill_token_truncation() is True

    scheduler.vllm_config.model_config.hf_config.compress_ratios = None
    scheduler.group_unique_specs = [[make_full_spec()], [make_mamba_spec()]]
    assert scheduler._needs_prefill_token_truncation() is True

    scheduler.group_unique_specs = [[make_full_spec()], [make_circular_spec()]]
    assert scheduler._needs_prefill_token_truncation() is False


def test_truncate_request_for_prefill_is_idempotent_for_token_ids() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.need_truncate = True
    request = make_request(
        prompt_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        _all_token_ids=[1, 2, 3],
        kv_transfer_params={},
        max_tokens=8,
    )

    scheduler._truncate_request_for_prefill(request)
    scheduler._truncate_request_for_prefill(request)

    assert request.prompt_token_ids == [1, 2]
    assert request._all_token_ids == [1, 2]
    assert request.num_prompt_tokens == 2
    assert request.max_tokens == 1
    assert request.kv_transfer_params["_p_side_truncated"] is True


def test_truncate_request_for_prefill_supports_prompt_embeddings() -> None:
    scheduler = MooncakeBaseConnectorScheduler.__new__(MooncakeBaseConnectorScheduler)
    scheduler.need_truncate = True
    prompt_embeds = torch.arange(12).reshape(3, 4)
    request = make_request(
        prompt_token_ids=None,
        prompt_embeds=prompt_embeds,
        num_prompt_tokens=3,
        _all_token_ids=[1, 2, 3],
        kv_transfer_params={},
    )

    scheduler._truncate_request_for_prefill(request)

    assert torch.equal(request.prompt_embeds, prompt_embeds[:2])
    assert request.num_prompt_tokens == 2


def test_split_producer_withholds_addresses_from_old_consumer() -> None:
    from dataclasses import replace

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import POOL_LAYOUT_MISMATCH, POOL_LOCAL_IDS_V1

    metadata = replace(make_transfer_metadata(), block_pool_ids=(0, 1), num_blocks_per_group=(32, 8))
    thread = make_sending_thread({0: metadata})
    sock = MagicMock()
    encode = msgspec.msgpack.encode
    sock.recv_multipart.side_effect = [
        [b"old", b"", encode((b"get_meta_msg",))],
        [b"new", b"", encode((b"get_meta_msg", POOL_LOCAL_IDS_V1))],
        _StopLoop(),
    ]
    with pytest.raises(_StopLoop):
        thread._run_busy_loop(sock)
    assert sock.send_multipart.call_args_list == [
        call((b"old", b"", POOL_LAYOUT_MISMATCH)),
        call((b"new", b"", thread.encoded_metadata)),
    ]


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
    result.connector_scheduler = MooncakePullConnectorScheduler.__new__(MooncakePullConnectorScheduler)
    result.connector_scheduler.need_truncate = True
    return result


def make_prefix_request(num_tokens, params, use_embeds=False):
    request = Request(
        request_id="prefill",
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
        thread.remote_sockets["tcp://10.0.0.1:6000"].append(socket)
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
    thread.add_delayed_request("pending", time.time())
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
    scheduler._sending_thread = MagicMock()
    scheduler._recving_thread = MagicMock()
    scheduler._reqs_need_recv["recv"] = MagicMock()
    scheduler._reqs_need_send["send"] = time.time()
    scheduler._reqs_in_batch.add("recv")
    scheduler._reqs_recv_info["recv"] = ("10.0.0.1", 6000, "remote")
    connector = MooncakePullConnector.__new__(MooncakePullConnector)
    connector.connector_scheduler = scheduler

    connector.shutdown()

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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    assert decoded.metadata_by_pp_rank[0].indexer_replication_sizes == sizes


def test_sending_thread_serializes_kimi_k31_paired_handoff_geometry() -> None:
    geometry = [(("torch.bfloat16", (128, 1, 128), (128, 128, 1)),)]
    metadata = replace(make_transfer_metadata(), kimi_k31_bf16_geometry=geometry)
    thread = make_sending_thread({0: metadata, 1: metadata}, tp_size=2)
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    assert decoded.metadata_by_pp_rank[0].kimi_k31_bf16_geometry == geometry

    incompatible = replace(metadata, kimi_k31_bf16_geometry=[(("torch.float16", (128, 1, 128), (128, 128, 1)),)])
    with pytest.raises(ValueError, match="kimi_k31_bf16_geometry"):
        make_sending_thread({0: metadata, 1: incompatible}, tp_size=2)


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
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    assert decoded.metadata_by_pp_rank[0].indexer_replication_sizes == [0, 8]


def test_sending_thread_publishes_cp_interleave() -> None:
    metadata = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=128)
    thread = make_sending_thread({0: metadata})
    decoded = msgspec.msgpack.decode(thread.encoded_metadata, type=MooncakeTransferMetadataGroups)
    assert decoded.metadata_by_pp_rank[0].cp_kv_cache_interleave_size == 128


def test_sending_thread_rejects_inconsistent_cp_interleave() -> None:
    first = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=128)
    second = replace(make_transfer_metadata(), cp_kv_cache_interleave_size=256)
    with pytest.raises(ValueError, match="cp_kv_cache_interleave_size"):
        make_sending_thread({0: first, 1: second}, tp_size=2)
