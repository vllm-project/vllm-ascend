from __future__ import annotations

import json
import threading
import time
from typing import TYPE_CHECKING, Any

import regex as re
import vllm.envs as envs
import zmq
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (
    LOOKUP_MSG,
    RESET_MSG,
    RESP_ERR,
    RESP_OK,
)
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker

# Default per-call deadline in milliseconds for send, reply wait and reply validation.
DEFAULT_TIMEOUT_MS = 5000
WARN_EVERY_N = 100
SHUTDOWN_JOIN_TIMEOUT_S = 2.0

ENVELOPE_VERSION = 1
INT_FRAME_BYTES = 4
EXPECTED_LOOKUP_FRAMES = 5
MAX_HASH_CHARS = 1024
MAX_HASHES = 1_048_576
MAX_GROUPS = 4096

LOOKUP_STATUS_OK = "ok"
LOOKUP_STATUS_ERROR = "error"

# Server poll interval in milliseconds; also the reopen retry interval.
SERVER_POLL_INTERVAL_MS = 100

_OK_FIELDS = frozenset({"version", "status", "hit_tokens", "tail_key_boundaries"})
_ERROR_FIELDS = frozenset({"version", "status", "code", "message"})
_SERVER_ERROR_CODES = frozenset({"frame_count", "field_invalid", "decode_error", "backend_error", "internal_error"})


class ProtocolViolation(ValueError):
    """Malformed lookup RPC frame or envelope."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


_MAX_SOCKOPT_MS = 2**31 - 1


def validate_timeout_ms(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"lookup_rpc_timeout_ms must be a positive int of milliseconds, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(
            f"lookup_rpc_timeout_ms must be a positive int of milliseconds, got {value}; "
            "0 and negative values are not treated as an unbounded wait"
        )
    if value > _MAX_SOCKOPT_MS:
        # ZMQ socket timeout options take a 32-bit int.
        raise ValueError(
            f"lookup_rpc_timeout_ms must not exceed {_MAX_SOCKOPT_MS} ms, got {value}; "
            "a value that cannot be honoured as a deadline is not accepted"
        )
    return value


def classify_zmq_error(exc: zmq.ZMQError, stage: str) -> str:  # type: ignore
    """Map a socket error to a ``<stage>:<cause>`` failure code.

    ZMQ error numbers come from ``zmq.constants``, not the OS ``errno`` module.
    """
    if isinstance(exc, zmq.Again):  # type: ignore[attr-defined]
        return f"{stage}:timeout"
    if exc.errno == int(zmq.constants.EFSM):  # type: ignore[attr-defined]
        return f"{stage}:req_state"
    return f"{stage}:transport"


# Keep a sub-millisecond remainder from becoming a zero timeout.
def _sockopt_ms(value: int) -> int:
    return max(1, value)


def _ok_envelope(hit_tokens: int, tail_key_boundaries: tuple[TailKeyBoundary, ...]) -> dict[str, Any]:
    return {
        "version": ENVELOPE_VERSION,
        "status": LOOKUP_STATUS_OK,
        "hit_tokens": hit_tokens,
        "tail_key_boundaries": tail_key_boundaries,
    }


def _error_envelope(code: str, message: str) -> dict[str, Any]:
    return {
        "version": ENVELOPE_VERSION,
        "status": LOOKUP_STATUS_ERROR,
        "code": code,
        "message": _sanitize(message),
    }


_HEX_RUN = re.compile(r"[0-9a-fA-F]{16,}")


def _sanitize(message: object) -> str:
    """Redact block-hash-like hex runs and replace binary payloads in messages."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(message))}-byte binary frame>"
    collapsed = " ".join(str(message).split())
    collapsed = _HEX_RUN.sub("<redacted>", collapsed)
    return collapsed[:160]


def _request_counts(token_len: int, hashes: list[Any], groups: list[Any]) -> str:
    return f"token_len={token_len} hash_count={len(hashes)} group_count={len(groups)}"


def _decode_boundaries(
    raw: Any,
    token_len: int,
    group_ids: list[int] | None = None,
) -> tuple[TailKeyBoundary, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ProtocolViolation("decode:field_invalid")
    boundaries = []
    seen = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ProtocolViolation("decode:field_invalid")
        group_id, num_tokens = item
        if type(group_id) is not int or group_id < 0:
            raise ProtocolViolation("decode:field_invalid")
        if type(num_tokens) is not int or num_tokens < 0 or num_tokens > token_len:
            raise ProtocolViolation("decode:field_invalid")
        if group_ids is not None and group_id not in group_ids:
            raise ProtocolViolation("decode:field_invalid")
        if group_id in seen:
            raise ProtocolViolation("decode:field_invalid")
        seen.add(group_id)
        boundaries.append(TailKeyBoundary(group_id, num_tokens))
    return tuple(boundaries)


def decode_lookup_result(
    payload: Any,
    token_len: int,
    group_ids: list[int] | None = None,
) -> StoreLookupResult:
    """Validate one response envelope; raise ProtocolViolation on anything else."""
    if not isinstance(payload, dict):
        raise ProtocolViolation("decode:decode_error")
    fields = frozenset(payload)
    if fields not in (_OK_FIELDS, _ERROR_FIELDS):
        raise ProtocolViolation("decode:field_invalid")
    version = payload.get("version")
    if type(version) is not int or version != ENVELOPE_VERSION:
        raise ProtocolViolation("decode:decode_error")
    status = payload.get("status")
    if status == LOOKUP_STATUS_ERROR:
        code = payload.get("code")
        if not isinstance(code, str) or code not in _SERVER_ERROR_CODES:
            raise ProtocolViolation("decode:field_invalid")
        raise ProtocolViolation(f"server:{code}")
    if status != LOOKUP_STATUS_OK:
        raise ProtocolViolation("decode:field_invalid")
    hit_tokens = payload.get("hit_tokens")
    if type(hit_tokens) is not int or hit_tokens < 0 or hit_tokens > token_len:
        raise ProtocolViolation("decode:field_invalid")
    boundaries = _decode_boundaries(payload.get("tail_key_boundaries"), token_len, group_ids)
    return StoreLookupResult(hit_tokens, boundaries)


# Request token counts are unsigned 32-bit values.
_LOOKUP_INT_BYTES_LEN = INT_FRAME_BYTES
SHARED_MTP_LOOKUP_MSG = b"shared_mtp_lookup"
DESCRIBE_SHARED_GROUPS_MSG = b"ascend_shared_groups_v1"


def validate_shared_groups(description, group_count):
    """Validate worker-owned group IDs against the scheduler's allocation."""
    if not isinstance(description, dict) or description.get("version") != 1:
        raise ValueError("Invalid shared pool group description version")
    if type(description.get("group_count")) is not int or description["group_count"] != group_count:
        raise ValueError("Shared pool worker/scheduler group count mismatch")
    for name in ("target_groups", "prefix_groups"):
        groups = description.get(name)
        if (
            not isinstance(groups, list)
            or not groups
            or any(type(gid) is not int or not 0 <= gid < group_count for gid in groups)
            or groups != sorted(set(groups))
        ):
            raise ValueError(f"Invalid shared pool {name}")
    if not set(description["prefix_groups"]) <= set(description["target_groups"]):
        raise ValueError("Shared prefix groups must belong to target groups")
    if type(description.get("stateful")) is not bool:
        raise ValueError("Shared pool description is missing stateful semantics")
    return description


def get_shared_groups(vllm_config, cache_config, *, store_tp: int | None = None):
    # Worker registration precedes scheduler construction. Use its full owner
    # metadata: scheduler configs may retain only one representative per group.
    client = LookupKeyClient(vllm_config)
    try:
        return client.describe_shared_groups(len(cache_config.kv_cache_groups), store_tp=store_tp)
    finally:
        client.close()


def get_zmq_rpc_path_lookup(vllm_config: VllmConfig) -> str:
    # NOTE: This isolates lookup IPC paths only. MooncakeConnector (V1) worker
    # handshake ports and MooncakeConnectorV2 scheduler control ports may still
    # overlap ports reserved by other workers or components. DP indices do not
    # guarantee disjoint TCP port ranges.
    # Dense engines reset their compute DP rank, but retain their serving index.
    dp_index = vllm_config.parallel_config.data_parallel_index
    base_url = envs.VLLM_RPC_BASE_PATH
    rpc_port = 0
    extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
    if "lookup_rpc_port" in extra_config:
        rpc_port = extra_config["lookup_rpc_port"]
    elif "mooncake_rpc_port" in extra_config:
        rpc_port = extra_config["mooncake_rpc_port"]
        logger.warning(
            "It is recommended to use the lookup_rpc_port, as the mooncake_rpc_port will be removed in the future."
        )
    logger.debug("Base URL: %s, RPC Port: %s", base_url, rpc_port)
    return f"ipc://{base_url}/lookup_rpc_port_{rpc_port}_dp_rank{dp_index}"


class LookupKeyClient:
    """Scheduler-side REQ client that fails open to "no external hit tokens".

    A failed lookup returns 0 external hit tokens and rebuilds the socket in the
    same call, so later lookups can succeed.
    """

    def __init__(self, vllm_config: VllmConfig, clock: Any = time.monotonic):
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder()
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
        self.timeout_ms = validate_timeout_ms(extra_config.get("lookup_rpc_timeout_ms", DEFAULT_TIMEOUT_MS))
        self._clock = clock
        self._budget_start = clock()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        self.socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = self._open_socket()
        self._closed = False
        self.failure_counts: dict[str, int] = {}

    def _open_socket(self) -> Any:
        socket = make_zmq_socket(
            self.ctx,
            self.socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )
        socket.setsockopt(zmq.SNDTIMEO, _sockopt_ms(self.timeout_ms))  # type: ignore[attr-defined]
        socket.setsockopt(zmq.RCVTIMEO, _sockopt_ms(self.timeout_ms))  # type: ignore[attr-defined]
        return socket

    @property
    def closed(self) -> bool:
        return self._closed

    def snapshot(self) -> dict[str, int]:
        return dict(self.failure_counts)

    def _start_budget(self) -> None:
        self._budget_start = self._clock()

    def _elapsed_us(self) -> int:
        return max(0, int((self._clock() - self._budget_start) * 1_000_000))

    def _remaining_ms(self) -> int:
        return (self.timeout_ms * 1000 - self._elapsed_us()) // 1000

    def _elapsed_ms(self) -> int:
        return self._elapsed_us() // 1000

    def _note_failure(self, code: str, detail: str) -> None:
        count = self.failure_counts.get(code, 0) + 1
        self.failure_counts[code] = count
        if count == 1 or count % WARN_EVERY_N == 0:
            logger.warning(
                "KV pool lookup RPC failed; reporting 0 external hit tokens code=%s stage=%s elapsed_ms=%d %s total=%d",
                code,
                code.split(":", 1)[0],
                self._elapsed_ms(),
                detail,
                count,
            )

    def _recover(self) -> None:
        retiring = self.socket
        self.socket = None  # type: ignore[assignment]
        try:
            retiring.close(linger=0)
        except Exception as exc:  # pragma: no cover
            logger.debug("KV pool lookup REQ retirement raised: %s", type(exc).__name__)
        try:
            self.socket = self._open_socket()
        except Exception as exc:
            # Leave self.socket as None; the next call retries the open.
            self._note_failure("recover:open_error", f"op=recover {type(exc).__name__}")
            logger.warning("KV pool lookup REQ reopen failed; lookups stay fail-open until it succeeds")

    def _fail(self, code: str, detail: str) -> StoreLookupResult:
        self._note_failure(code, detail)
        self._recover()
        return StoreLookupResult(0)

    def lookup(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        hbm_hit_tokens: int = 0,
        *,
        draft_suffixes: list[int | str] | None = None,
    ) -> StoreLookupResult:
        """Return the recoverable prefix length and per-group tail-key boundaries."""
        if self._closed:
            return StoreLookupResult(0)

        self._start_budget()
        groups = kv_cache_group_ids or [0]
        detail = _request_counts(token_len, block_hashes, groups)
        if self.socket is None:
            # A previous reopen failed; _fail retries the open.
            return self._fail("send:socket_unavailable", detail)
        hash_strs = [h.hex() for h in block_hashes]
        hash_frames = self.encoder.encode(hash_strs if draft_suffixes is None else (hash_strs, draft_suffixes))
        kv_group_frames = self.encoder.encode(groups)
        all_frames = [
            LOOKUP_MSG if draft_suffixes is None else SHARED_MTP_LOOKUP_MSG,
            token_len.to_bytes(INT_FRAME_BYTES, byteorder="big"),
            *kv_group_frames,
            hbm_hit_tokens.to_bytes(INT_FRAME_BYTES, byteorder="big"),
            *hash_frames,
        ]

        send_budget_ms = self._remaining_ms()
        if send_budget_ms <= 0:
            # Encoding already spent the budget; do not send.
            return self._fail("send:timeout", detail)
        # Re-arm SNDTIMEO with the remaining budget instead of the full timeout.
        self.socket.setsockopt(zmq.SNDTIMEO, _sockopt_ms(send_budget_ms))  # type: ignore[attr-defined]

        try:
            self.socket.send_multipart(all_frames, copy=False)
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            return self._fail(classify_zmq_error(exc, "send"), detail)

        remaining_ms = self._remaining_ms()
        if remaining_ms <= 0:
            return self._fail("recv:timeout", detail)
        self.socket.setsockopt(zmq.RCVTIMEO, _sockopt_ms(remaining_ms))  # type: ignore[attr-defined]
        try:
            resp_frames = self.socket.recv_multipart(copy=False)
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            return self._fail(classify_zmq_error(exc, "recv"), detail)

        try:
            payload = self._decode_response(resp_frames)
            result = decode_lookup_result(payload, token_len, groups)
        except ProtocolViolation as viol:
            return self._fail(viol.code, detail)
        except Exception as exc:  # keep decoder errors fail-open
            logger.debug("KV pool lookup response decode raised: %s", type(exc).__name__)
            return self._fail("decode:decode_error", detail)

        # Validation counts against the same budget.
        if self._remaining_ms() <= 0:
            return self._fail("recv:timeout", detail)
        return result

    def _decode_response(self, resp_frames: Any) -> Any:
        frames = [bytes(frame) for frame in resp_frames]
        if len(frames) != 1:
            raise ProtocolViolation("decode:frame_count")
        if not frames[0]:
            raise ProtocolViolation("decode:decode_error")
        return self.decoder.decode(frames)

    def reset(self) -> bool:
        """Ask rank 0 to drain queued puts, then ``remove_all(force=True)``.

        Uses the lookup budget and recovery rule; the reply stays RESP_OK/RESP_ERR.
        """
        if self._closed:
            return False

        self._start_budget()
        if self.socket is None:
            self._note_failure("reset:socket_unavailable", "op=reset")
            self._recover()
            return False
        try:
            self.socket.send(RESET_MSG)
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            self._note_failure(classify_zmq_error(exc, "reset"), "op=reset")
            self._recover()
            return False

        remaining_ms = self._remaining_ms()
        if remaining_ms <= 0:
            self._note_failure("reset:timeout", "op=reset")
            self._recover()
            return False
        self.socket.setsockopt(zmq.RCVTIMEO, _sockopt_ms(remaining_ms))  # type: ignore[attr-defined]
        try:
            resp = self.socket.recv()
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            self._note_failure(classify_zmq_error(exc, "reset"), "op=reset")
            self._recover()
            return False

        if self._remaining_ms() <= 0:
            self._note_failure("reset:timeout", "op=reset")
            self._recover()
            return False
        return bytes(resp) == RESP_OK

    def describe_shared_groups(self, group_count, *, store_tp: int | None = None):
        if self._closed:
            raise RuntimeError("Shared pool lookup client is closed")
        if self.socket is None:
            self.close()
            raise RuntimeError("Shared pool lookup socket is unavailable")
        try:
            frames = [DESCRIBE_SHARED_GROUPS_MSG]
            if store_tp is not None:
                frames.append(str(store_tp).encode())
            self.socket.send_multipart(frames)
            response = self.socket.recv()
            description = json.loads(response)
            if isinstance(description, dict) and description.get("error"):
                raise RuntimeError(f"Shared pool lookup failed: {description['error']}")
            return validate_shared_groups(description, group_count)
        except zmq.Again as exc:  # type: ignore[attr-defined]
            # A timeout raises instead of degrading to a cache miss.
            self.close()
            raise RuntimeError(
                f"Shared pool lookup timed out after {self.timeout_ms} ms; the worker may not be serving yet"
            ) from exc
        except Exception:
            self.close()
            # Ownership errors cannot safely degrade to a prefix-cache miss.
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.socket is not None:
                self.socket.close(linger=0)
        finally:
            # Close the private context too so repeated failures do not leak ZMQ IO threads.
            self.ctx.term()


class LookupKeyServer:
    """Worker-side REP server: one reply per request.

    Malformed requests get an error envelope and the loop keeps serving; a broken
    REP socket is rebuilt inside the loop.
    """

    def __init__(
        self,
        pool_worker: BaseKVPoolWorker,
        vllm_config: VllmConfig,
    ):
        self.decoder = MsgpackDecoder()
        self.encoder = MsgpackEncoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        self.socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = self._open_socket()

        self.pool_worker = pool_worker
        self.running = True
        self._closed = False
        self.failure_counts: dict[str, int] = {}
        # Set by close() so the reopen backoff wait returns immediately.
        self._reopen_backoff = threading.Event()

        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _open_socket(self) -> Any:
        return make_zmq_socket(
            self.ctx,
            self.socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

    def snapshot(self) -> dict[str, int]:
        return dict(self.failure_counts)

    def _note_failure(self, code: str, detail: str) -> None:
        count = self.failure_counts.get(code, 0) + 1
        self.failure_counts[code] = count
        if count == 1 or count % WARN_EVERY_N == 0:
            logger.warning(
                "KV pool lookup RPC request failed code=%s stage=%s %s total=%d",
                code,
                code.split(":", 1)[0],
                detail,
                count,
            )

    def _rebuild_socket(self, poller: zmq.Poller) -> None:  # type: ignore
        retiring = self.socket
        self.socket = None  # type: ignore[assignment]
        # Unregister before closing; a stale handle raises ENOTSOCK.
        try:
            poller.unregister(retiring)
        except Exception as exc:  # pragma: no cover
            logger.debug("KV pool lookup REP unregister raised: %s", type(exc).__name__)
        try:
            retiring.close(linger=0)
        except Exception as exc:  # pragma: no cover
            logger.debug("KV pool lookup REP retirement raised: %s", type(exc).__name__)
        try:
            self.socket = self._open_socket()
        except Exception as exc:
            # Leave self.socket as None; the next pass retries the open.
            self.socket = None  # type: ignore[assignment]
            self._note_failure("server:open_error", f"op=rebuild {type(exc).__name__}")
            return
        poller.register(self.socket, zmq.POLLIN)  # type: ignore[attr-defined]

    def _encode(self, envelope: dict[str, Any]) -> list[bytes]:
        frames = [bytes(frame) for frame in self.encoder.encode(envelope)]
        if len(frames) != 1:
            raise ProtocolViolation("decode:frame_count")
        return frames

    @staticmethod
    def _read_int_frame(frame: Any) -> int:
        raw = bytes(frame)
        if len(raw) != INT_FRAME_BYTES:
            raise ProtocolViolation("decode:field_invalid")
        return int.from_bytes(raw, byteorder="big")

    def _decode_list(self, frame: Any) -> Any:
        try:
            return self.decoder.decode([bytes(frame)])
        except ProtocolViolation:
            raise
        except Exception as exc:
            raise ProtocolViolation("decode:decode_error") from exc

    def _handle_lookup(self, all_frames: list[Any], *, shared_mtp: bool = False) -> list[bytes]:
        if len(all_frames) != EXPECTED_LOOKUP_FRAMES:
            raise ProtocolViolation("decode:frame_count")
        token_len = self._read_int_frame(all_frames[1])
        kv_group_ids = self._decode_list(all_frames[2])
        hbm_hit_tokens = self._read_int_frame(all_frames[3])
        payload = self._decode_list(all_frames[4])

        if shared_mtp:
            # The trailing frame holds (hashes, draft_suffixes); msgpack decodes the
            # tuple as a list.
            if not isinstance(payload, list) or len(payload) != 2:
                raise ProtocolViolation("decode:field_invalid")
            hashes_str, draft_suffixes = payload
            # An empty suffix list is valid; the worker indexes it against the hash list.
            if not isinstance(draft_suffixes, list):
                raise ProtocolViolation("decode:field_invalid")
            if any(type(s) is not int and not isinstance(s, str) for s in draft_suffixes):
                raise ProtocolViolation("decode:field_invalid")
        else:
            hashes_str = payload
            draft_suffixes = None

        if not isinstance(kv_group_ids, list) or not 1 <= len(kv_group_ids) <= MAX_GROUPS:
            raise ProtocolViolation("decode:field_invalid")
        if any(type(gid) is not int or gid < 0 for gid in kv_group_ids):
            raise ProtocolViolation("decode:field_invalid")
        if len(set(kv_group_ids)) != len(kv_group_ids):
            raise ProtocolViolation("decode:field_invalid")
        if not isinstance(hashes_str, list) or len(hashes_str) > MAX_HASHES:
            raise ProtocolViolation("decode:field_invalid")
        if any(not isinstance(h, str) or not h or len(h) > MAX_HASH_CHARS for h in hashes_str):
            raise ProtocolViolation("decode:field_invalid")
        if shared_mtp and len(draft_suffixes) > len(hashes_str):
            raise ProtocolViolation("decode:field_invalid")
        if hbm_hit_tokens > token_len:
            raise ProtocolViolation("decode:field_invalid")

        detail = _request_counts(token_len, hashes_str, kv_group_ids)
        try:
            result = self.pool_worker.lookup_scheduler(
                token_len,
                hashes_str,
                kv_group_ids,
                use_layerwise=False,
                hbm_hit_tokens=hbm_hit_tokens,
                **({"draft_suffixes": draft_suffixes} if shared_mtp else {}),
            )
        except Exception as exc:
            self._note_failure("server:backend_error", detail)
            logger.debug("KV pool lookup backend raised: %s", type(exc).__name__)
            return self._encode(_error_envelope("backend_error", "backend lookup failed"))

        if not isinstance(result, StoreLookupResult):
            self._note_failure("server:field_invalid", detail)
            return self._encode(_error_envelope("field_invalid", "backend result has the wrong type"))
        try:
            checked = decode_lookup_result(
                _ok_envelope(result.hit_length, result.tail_key_boundaries),
                token_len,
                kv_group_ids,
            )
        except ProtocolViolation:
            self._note_failure("server:field_invalid", detail)
            return self._encode(_error_envelope("field_invalid", "backend lookup result out of range"))

        logger.debug(
            "KV pool lookup response token_len=%d group_count=%d hit_tokens=%d boundaries=%d",
            token_len,
            len(kv_group_ids),
            checked.hit_length,
            len(checked.tail_key_boundaries),
        )
        return self._encode(_ok_envelope(checked.hit_length, checked.tail_key_boundaries))

    def _handle_describe_shared_groups(self, all_frames: list[Any]) -> list[bytes]:
        # Both success and error replies are JSON objects.
        if len(all_frames) not in (1, 2):
            self._note_failure("decode:frame_count", f"frames={len(all_frames)}")
            return [json.dumps({"version": 1, "error": "shared group description frame count"}).encode()]
        detail = f"frames={len(all_frames)}"
        store_tp = None
        if len(all_frames) == 2:
            try:
                store_tp = int(bytes(all_frames[1]))
            except (TypeError, ValueError):
                self._note_failure("decode:field_invalid", detail)
                return [json.dumps({"version": 1, "error": "shared group description store_tp"}).encode()]
        shared = getattr(self.pool_worker, "shared_pool", None)
        if shared is None:
            self._note_failure("server:backend_error", detail)
            logger.error("KV pool shared pool is not enabled")
            return [json.dumps({"version": 1, "error": "shared pool is not enabled"}).encode()]
        try:
            description = shared.describe_groups() if store_tp is None else shared.describe_groups(store_tp)
        except Exception as exc:
            self._note_failure("server:backend_error", detail)
            logger.error("KV pool shared group description failed: %s", type(exc).__name__)
            return [json.dumps({"version": 1, "error": "shared group description failed"}).encode()]
        return [json.dumps(description).encode()]

    def _handle_reset(self, all_frames: list[Any]) -> list[bytes]:
        if len(all_frames) != 1:
            raise ProtocolViolation("decode:frame_count")
        try:
            self.pool_worker.reset_store()
        except Exception as exc:
            self._note_failure("reset:backend_error", "op=reset")
            logger.warning("AscendStore reset via remove_all failed: %s", type(exc).__name__)
            return [RESP_ERR]
        logger.info("AscendStore reset via remove_all succeeded.")
        return [RESP_OK]

    def _serve_iteration(self, poller: zmq.Poller) -> None:  # type: ignore
        if self.socket is None:
            # The previous rebuild failed to open a socket; retry with a backoff wait.
            self._rebuild_socket(poller)
            if self.socket is None:
                self._reopen_backoff.wait(SERVER_POLL_INTERVAL_MS / 1000)
            return
        try:
            readable = poller.poll(timeout=SERVER_POLL_INTERVAL_MS)
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            if not self.running:
                return
            # Poll error: the REP handle is unusable, rebuild it.
            self._note_failure(classify_zmq_error(exc, "server"), "op=poll")
            logger.debug("KV pool lookup poll failed; rebuilding REP handle: %s", type(exc).__name__)
            self._rebuild_socket(poller)
            return
        if not readable:
            return

        try:
            all_frames = list(self.socket.recv_multipart(copy=False))
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            if not self.running:
                return
            if isinstance(exc, zmq.Again):  # type: ignore[attr-defined]
                return
            self._note_failure("server:transport", "op=recv")
            logger.debug("Failed to receive KV pool lookup request: %s", type(exc).__name__)
            self._rebuild_socket(poller)
            return

        if not all_frames:
            self._note_failure("decode:frame_count", "frames=0")
            response = self._encode(_error_envelope("frame_count", "empty request"))
        else:
            msg_type = bytes(all_frames[0])
            detail = f"frames={len(all_frames)}"
            try:
                if msg_type in (LOOKUP_MSG, SHARED_MTP_LOOKUP_MSG):
                    response = self._handle_lookup(all_frames, shared_mtp=msg_type == SHARED_MTP_LOOKUP_MSG)
                elif msg_type == DESCRIBE_SHARED_GROUPS_MSG:
                    response = self._handle_describe_shared_groups(all_frames)
                elif msg_type == RESET_MSG:
                    response = self._handle_reset(all_frames)
                else:
                    logger.warning(
                        "LookupKeyServer received unknown msg_type len=%d value=%s",
                        len(msg_type),
                        _sanitize(msg_type),
                    )
                    self._note_failure("decode:field_invalid", detail)
                    response = self._encode(_error_envelope("field_invalid", "unknown msg_type"))
            except ProtocolViolation as viol:
                self._note_failure(viol.code, detail)
                response = self._encode(
                    _error_envelope(viol.code.split(":", 1)[1], "request rejected by protocol validation")
                )
            except Exception as exc:  # pragma: no cover
                self._note_failure("unexpected:internal_error", detail)
                logger.error("Error handling lookup request: %s", type(exc).__name__)
                response = self._encode(_error_envelope("internal_error", "internal lookup failure"))

        try:
            self.socket.send_multipart(response, copy=False)
        except zmq.ZMQError as exc:  # type: ignore[attr-defined]
            if self.running:
                self._note_failure("server:transport", "op=send")
                logger.debug("Failed to send KV pool lookup response: %s", type(exc).__name__)
                self._rebuild_socket(poller)

    def _serve(self) -> None:
        poller = zmq.Poller()  # type: ignore[attr-defined]
        poller.register(self.socket, zmq.POLLIN)  # type: ignore[attr-defined]
        try:
            while self.running:
                try:
                    self._serve_iteration(poller)
                except Exception as exc:  # pragma: no cover
                    self._note_failure("unexpected:internal_error", "stage=loop")
                    logger.error("KV pool lookup server iteration raised: %s", type(exc).__name__)
        finally:
            if self.socket is not None:
                try:
                    poller.unregister(self.socket)
                except Exception as exc:  # pragma: no cover
                    logger.debug("KV pool lookup server unregister raised: %s", type(exc).__name__)
                self.socket.close(linger=0)
            self.ctx.term()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.running = False
        self._reopen_backoff.set()
        self.thread.join(SHUTDOWN_JOIN_TIMEOUT_S)
        if self.thread.is_alive():
            logger.warning(
                "KV pool lookup server thread still running after %.1f s; an in-flight "
                "backend call keeps it alive, and the daemon flag keeps the process exiting",
                SHUTDOWN_JOIN_TIMEOUT_S,
            )
