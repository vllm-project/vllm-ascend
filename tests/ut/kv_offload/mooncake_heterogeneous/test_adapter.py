# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import msgspec
import pytest
from zmq.constants import SocketOption, SocketType
from zmq.error import ZMQError
from zmq.sugar.context import Context
from zmq.sugar.socket import Socket

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.adapter import (
    MooncakeHeterogeneousXferAdapter,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
)

from .helpers import (
    DECODE_HOST,
    DECODE_RPC_PORT,
    LAYER_NAMES,
    decode_reply,
    free_port,
    make_xfer_metadata,
)

DECODE_IDENTITY = b"decode-identity"


# Wire protocol
# --------------------------------------------------------------------------


def test_decodes_upstream_metadata_ignoring_unknown_fields() -> None:
    payload = msgspec.msgpack.encode(
        {
            "remote_hostname": DECODE_HOST,
            "remote_port": DECODE_RPC_PORT,
            "remote_tp_size": 2,
            "remote_tp_rank": 1,
            "req_blocks": {"d-0": ("t-0", [[7, 8]])},
            "kv_caches_base_addr": [4096],
            "block_lens": [256],
            "kv_block_lens": [128],
            "registered_layer_names": ["layer.0"],
            "registered_layer_indices": [0],
            "registered_group_indices": [0],
            "registered_shared_group_ids": [[0]],
            "registered_row_offsets": [-1],
        }
    )
    metadata = msgspec.msgpack.decode(payload, type=MooncakeXferMetadata)

    assert metadata.req_blocks == {"d-0": ("t-0", [[7, 8]])}
    assert metadata.remote_pp_size == 1


def test_continue_carries_no_ok_reqs() -> None:
    # ok_reqs would make Decode start decoding before the KV is written.
    payload = msgspec.msgpack.encode(MooncakeXferResponse(status=MooncakeXferResponseStatus.CONTINUE))

    assert "ok_reqs" not in msgspec.msgpack.decode(payload)


def test_to_agent_metadata_flattens_one_region_per_layer() -> None:
    layout = MooncakeHeterogeneousXferAdapter.to_agent_metadata(make_xfer_metadata(decode_block_len=512))

    assert layout["te_rpc_port"] == DECODE_RPC_PORT
    assert layout["layer_metadata"][LAYER_NAMES[0]]["kv_caches_base_addr"] == [0x10000]
    assert layout["layer_metadata"][LAYER_NAMES[0]]["block_len"] == [512]
    assert layout["layer_metadata"][LAYER_NAMES[0]]["kv_block_len"] == 256


def test_to_agent_metadata_derives_kv_block_len_when_decode_omits_it() -> None:
    metadata = make_xfer_metadata(kv_block_lens=[])

    layout = MooncakeHeterogeneousXferAdapter.to_agent_metadata(metadata)

    assert layout["layer_metadata"][LAYER_NAMES[0]]["kv_block_len"] == 32


def test_on_metadata_caches_the_layout_once_per_transfer() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(base_addresses=[0x1000]), DECODE_IDENTITY)
    adapter.on_metadata(make_xfer_metadata(base_addresses=[0x9000]), DECODE_IDENTITY)

    cached = adapter.get_remote_metadata("transfer-0")
    assert cached is not None
    assert cached["layer_metadata"][LAYER_NAMES[0]]["kv_caches_base_addr"] == [0x1000]


def test_mark_transfer_done_finishes_the_round() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(), None)

    response = adapter.mark_transfer_done("transfer-0", ok=True)

    assert response is not None
    assert response.status == MooncakeXferResponseStatus.FINISH
    assert response.ok_reqs == ["d-0"]
    assert adapter.get_remote_metadata("transfer-0") is None


def test_round_reply_waits_for_every_request_in_the_message() -> None:
    """Decode reads one reply per message, so a batched message needs one reply."""
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(req_blocks={"d-0": ("t-0", [[3]]), "d-1": ("t-1", [[4]])}), None)

    assert adapter.mark_transfer_done("t-0", ok=True) is None
    response = adapter.mark_transfer_done("t-1", ok=True)

    assert response is not None
    assert sorted(response.ok_reqs or []) == ["d-0", "d-1"]


def test_round_with_one_failure_reports_error() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(req_blocks={"d-0": ("t-0", [[3]]), "d-1": ("t-1", [[4]])}), None)

    assert adapter.mark_transfer_done("t-0", ok=False) is None
    response = adapter.mark_transfer_done("t-1", ok=True)

    assert response is not None
    assert response.status == MooncakeXferResponseStatus.ERROR
    assert sorted(response.err_reqs or []) == ["d-0", "d-1"]


def test_retry_reuses_the_live_round() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(req_blocks={"d-0": ("t-0", [[3]]), "d-1": ("t-1", [[4]])}), None)
    adapter.on_metadata(make_xfer_metadata(req_blocks={"d-0": ("t-0", [[3]])}), None)

    assert adapter.mark_transfer_done("t-0", ok=True) is None
    response = adapter.mark_transfer_done("t-1", ok=True)

    assert response is not None
    assert sorted(response.ok_reqs or []) == ["d-0", "d-1"]


def test_unknown_transfer_is_ignored() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(), None)

    assert adapter.mark_transfer_done("missing", ok=True) is None
    assert adapter.mark_transfer_done("transfer-0", ok=True) is not None


def test_wait_for_metadata_returns_the_layout_then_times_out() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    assert adapter.wait_for_metadata("transfer-0", timeout_s=0.05, poll_interval_s=0.01) is None

    adapter.on_metadata(make_xfer_metadata(), None)
    assert adapter.wait_for_metadata("transfer-0", timeout_s=0.5, poll_interval_s=0.01) is not None


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> list[MooncakeXferResponse]:
    captured: list[MooncakeXferResponse] = []
    monkeypatch.setattr(
        MooncakeHeterogeneousXferAdapter, "_reply_now", lambda self, sock, identity, response: captured.append(response)
    )
    return captured


def test_handle_replies_continue_without_ok_reqs(replies: list[MooncakeXferResponse]) -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    adapter._handle(MagicMock(), [DECODE_IDENTITY, msgspec.msgpack.encode(make_xfer_metadata())])

    assert [r.status for r in replies] == [MooncakeXferResponseStatus.CONTINUE]
    assert replies[0].ok_reqs is None


@pytest.mark.parametrize(
    "kwargs,expected_status,expected_text",
    [
        ({"remote_pp_size": 2}, MooncakeXferResponseStatus.ERROR, "pipeline parallelism"),
        ({"requires_draft_context_kv": True}, MooncakeXferResponseStatus.ERROR, "draft-context"),
        ({"layout_id": 0x1234, "base_addresses": []}, MooncakeXferResponseStatus.LAYOUT_MISS, "does not cache"),
    ],
)
def test_unsupported_decode_metadata_is_rejected(
    replies: list[MooncakeXferResponse],
    kwargs: dict[str, Any],
    expected_status: MooncakeXferResponseStatus,
    expected_text: str,
) -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    adapter._handle(MagicMock(), [DECODE_IDENTITY, msgspec.msgpack.encode(make_xfer_metadata(**kwargs))])

    assert replies[0].status == expected_status
    assert expected_text in (replies[0].err_msg or "")
    assert adapter.get_remote_metadata("transfer-0") is None


def test_late_metadata_for_an_abandoned_transfer_is_rejected(
    replies: list[MooncakeXferResponse],
) -> None:
    """Metadata arriving after the prefill-side timeout must not open a dead round."""
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.abandon_transfer("transfer-0")

    adapter._handle(MagicMock(), [DECODE_IDENTITY, msgspec.msgpack.encode(make_xfer_metadata())])

    assert replies[0].status == MooncakeXferResponseStatus.ERROR
    assert replies[0].err_reqs == ["d-0"]
    # Nothing is left behind: no round waits for a completion that never comes.
    assert adapter.get_remote_metadata("transfer-0") is None
    assert adapter._rounds == {}  # no round left behind


def test_abandon_transfer_drops_an_in_flight_round() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter.on_metadata(make_xfer_metadata(), DECODE_IDENTITY)
    assert adapter.get_remote_metadata("transfer-0") is not None

    adapter.abandon_transfer("transfer-0")

    assert adapter.get_remote_metadata("transfer-0") is None
    assert adapter._rounds == {}  # no round left behind
    # A retried transfer is not silently rejected forever.
    adapter.on_metadata(make_xfer_metadata(), DECODE_IDENTITY)
    assert adapter.get_remote_metadata("transfer-0") is not None


def test_undecodable_payload_is_reported_as_error(replies: list[MooncakeXferResponse]) -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    adapter._handle(MagicMock(), [DECODE_IDENTITY, b"\xc1not-a-map"])

    assert replies[0].status == MooncakeXferResponseStatus.ERROR


def test_unexpected_frame_count_is_dropped(replies: list[MooncakeXferResponse]) -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    adapter._handle(MagicMock(), [DECODE_IDENTITY])

    assert replies == []


def test_flush_swallows_send_errors() -> None:
    """A single failed send must not kill the listener thread."""
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)
    adapter._replies.put((b"identity", MooncakeXferResponse(status=MooncakeXferResponseStatus.FINISH)))
    sock = MagicMock()
    sock.send_multipart.side_effect = ZMQError(4)

    adapter._flush(sock)

    sock.send_multipart.assert_called_once()
    assert adapter._replies.empty()


class DecodePeer:
    """Minimal stand-in for the upstream Decode pull socket."""

    def __init__(self, endpoint: str) -> None:
        self._socket = Context.instance().socket(SocketType.DEALER)
        self._socket.setsockopt(SocketOption.LINGER, 0)
        self._socket.setsockopt(SocketOption.RCVTIMEO, 5000)
        self._socket.connect(endpoint)

    def pull(self, metadata: MooncakeXferMetadata) -> MooncakeXferResponse:
        self._socket.send(msgspec.msgpack.encode(metadata))
        return decode_reply(self._socket.recv())

    def close(self) -> None:
        self._socket.close(linger=0)


def test_listener_answers_continue_then_finish() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", free_port())
    peer: DecodePeer | None = None
    try:
        try:
            adapter.start()
        except (RuntimeError, TimeoutError):
            # Some environments stub vLLM's socket factory; the listener cannot
            # be exercised without a real socket, so skip rather than fake it.
            pytest.skip("transfer adapter cannot start in this environment")
        if not isinstance(adapter._socket, Socket):
            pytest.skip("vLLM socket helper does not create real sockets here")
        peer = DecodePeer(adapter.address)
        accepted = peer.pull(make_xfer_metadata())
        assert accepted.status == MooncakeXferResponseStatus.CONTINUE
        assert accepted.ok_reqs is None

        assert adapter.mark_transfer_done("transfer-0", ok=True) is not None
        finished = decode_reply(peer._socket.recv())

        assert finished.status == MooncakeXferResponseStatus.FINISH
        assert finished.ok_reqs == ["d-0"]
    finally:
        if peer is not None:
            peer.close()
        adapter.stop()


def test_stop_is_safe_before_start_and_repeatable() -> None:
    adapter = MooncakeHeterogeneousXferAdapter("127.0.0.1", 0)

    adapter.stop()
    adapter.stop()
