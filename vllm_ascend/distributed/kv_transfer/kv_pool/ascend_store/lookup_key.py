from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING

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

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import restore_lookup_hashes
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker


# Request token counts are unsigned 32-bit values.
_LOOKUP_INT_BYTES_LEN = 4
_UINT32_MAX = (1 << 32) - 1

# V2 carries the request-hash granularity and only the suffix after the
# complete HBM-cached request hashes. The legacy message remains in use when
# there is no HBM prefix to omit.
LOOKUP_MSG_V2 = LOOKUP_MSG + b"_v2"

SHARED_MTP_LOOKUP_MSG = b"shared_mtp_lookup"
SHARED_MTP_LOOKUP_MSG_V2 = SHARED_MTP_LOOKUP_MSG + b"_v2"
_LOOKUP_V2_MSG_TYPES = (LOOKUP_MSG_V2, SHARED_MTP_LOOKUP_MSG_V2)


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
    def __init__(self, vllm_config: VllmConfig):
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder(tuple[int, tuple[TailKeyBoundary, ...]])
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REQ,  # type: ignore[attr-defined]
            bind=False,
        )
        self.socket.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
        self._closed = False

    @staticmethod
    def _validate_u32(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if not 0 <= value <= _UINT32_MAX:
            raise ValueError(f"{name} must be an unsigned 32-bit integer")

    def lookup(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        hbm_hit_tokens: int = 0,
        hash_block_size: int = 0,
        *,
        draft_suffixes: list[int | str] | None = None,
    ) -> StoreLookupResult:
        """Return the recoverable prefix length and per-group tail-key boundaries.

        ``hash_block_size`` enables the V2 suffix protocol when both it and
        ``hbm_hit_tokens`` are nonzero. A zero hash granularity retains the
        legacy protocol for backward compatibility. ``draft_suffixes`` uses
        request-absolute indexes and selects the shared-MTP V2 message type.
        """
        if self._closed:
            return StoreLookupResult(0)

        self._validate_u32("token_len", token_len)
        self._validate_u32("hbm_hit_tokens", hbm_hit_tokens)
        if not 0 <= hbm_hit_tokens <= token_len:
            raise ValueError("hbm_hit_tokens must be between zero and token_len")
        self._validate_u32("hash_block_size", hash_block_size)

        kv_cache_group_ids = kv_cache_group_ids or [0]
        if hbm_hit_tokens > 0 and hash_block_size > 0:
            max_hashes = token_len // hash_block_size
            logical_hash_count = min(len(block_hashes), max_hashes)
            omitted_hashes = min(hbm_hit_tokens // hash_block_size, logical_hash_count)
            lookup_hashes = block_hashes[omitted_hashes:logical_hash_count]
            msg_type = LOOKUP_MSG_V2 if draft_suffixes is None else SHARED_MTP_LOOKUP_MSG_V2
        else:
            lookup_hashes = block_hashes
            msg_type = LOOKUP_MSG if draft_suffixes is None else SHARED_MTP_LOOKUP_MSG

        hash_strs = [h.hex() for h in lookup_hashes]
        hash_payload = hash_strs if draft_suffixes is None else (hash_strs, draft_suffixes)
        hash_frames = self.encoder.encode(hash_payload)
        kv_group_frames = self.encoder.encode(kv_cache_group_ids)
        all_frames = [
            msg_type,
            token_len.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),
            *kv_group_frames,
            hbm_hit_tokens.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),
        ]
        if msg_type in _LOOKUP_V2_MSG_TYPES:
            all_frames.append(hash_block_size.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"))
            all_frames.append(logical_hash_count.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"))
        all_frames.extend(hash_frames)

        try:
            self.socket.send_multipart(all_frames, copy=False)
            resp = self.socket.recv_multipart()
        except zmq.ZMQError:  # type: ignore[attr-defined]
            logger.exception("KV pool lookup failed; reporting 0 hit tokens")
            self.close()
            return StoreLookupResult(0)

        if msg_type in _LOOKUP_V2_MSG_TYPES and (not resp or bytes(resp[0]) == RESP_ERR):
            # Do not log response payloads: an incompatible peer may echo
            # request data. A REP/REQ failure invalidates this REQ socket.
            logger.error("Invalid KV pool lookup response; reporting 0 hit tokens")
            self.close()
            return StoreLookupResult(0)

        try:
            # Legacy LOOKUP_MSG intentionally keeps its historical decoder
            # contract: RESP_ERR/empty responses reach MsgpackDecoder and
            # raise its ValidationError instead of being converted to ValueError.
            hit_length, boundaries = self.decoder.decode(resp)
        except Exception as exc:
            if msg_type not in _LOOKUP_V2_MSG_TYPES:
                # Preserve the legacy client's validation-error contract.
                raise
            # Do not log response payloads: an incompatible peer may echo
            # request data. A REP/REQ failure invalidates this REQ socket.
            logger.error(
                "Invalid KV pool lookup response (%s); reporting 0 hit tokens",
                type(exc).__name__,
            )
            self.close()
            return StoreLookupResult(0)
        return StoreLookupResult(hit_length, boundaries)

    def reset(self) -> bool:
        """Ask rank 0 to drain queued puts, then ``remove_all(force=True)``."""
        self.socket.send(RESET_MSG)
        resp = self.socket.recv()
        return bytes(resp) == RESP_OK

    def describe_shared_groups(self, group_count, *, store_tp: int | None = None):
        if self._closed:
            raise RuntimeError("Shared pool lookup client is closed")
        try:
            frames = [DESCRIBE_SHARED_GROUPS_MSG]
            if store_tp is not None:
                frames.append(str(store_tp).encode())
            self.socket.send_multipart(frames)
            response = self.socket.recv()
            return validate_shared_groups(json.loads(response), group_count)
        except Exception:
            self.close()
            # Ownership errors cannot safely degrade to a prefix-cache miss.
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.socket.close(linger=0)
        finally:
            # Each client owns a private context. Close it too so repeated
            # lookup failures do not leak ZeroMQ IO threads.
            self.ctx.term()

    @property
    def closed(self) -> bool:
        return self._closed


class LookupKeyServer:
    def __init__(
        self,
        pool_worker: BaseKVPoolWorker,
        vllm_config: VllmConfig,
    ):
        self.decoder = MsgpackDecoder()
        self.encoder = MsgpackEncoder()
        self.ctx = zmq.Context()  # type: ignore[attr-defined]
        socket_path = get_zmq_rpc_path_lookup(vllm_config)
        self.socket = make_zmq_socket(
            self.ctx,
            socket_path,
            zmq.REP,  # type: ignore[attr-defined]
            bind=True,
        )

        self.pool_worker = pool_worker
        self.running = True
        self._closed = False

        def process_request():
            poller = zmq.Poller()  # type: ignore[attr-defined]
            poller.register(self.socket, zmq.POLLIN)  # type: ignore[attr-defined]
            try:
                while self.running:
                    if not poller.poll(timeout=100):
                        continue

                    # A failed receive leaves a REP socket in an unknown
                    # protocol state. Do not try to send a synthetic reply.
                    try:
                        all_frames = self.socket.recv_multipart(copy=False)
                    except zmq.ZMQError:  # type: ignore[attr-defined]
                        if self.running:
                            logger.exception("Failed to receive KV pool lookup request")
                        break

                    try:
                        if not all_frames:
                            raise ValueError("Lookup request is empty")
                        msg_type = bytes(all_frames[0])
                        if msg_type in (LOOKUP_MSG, LOOKUP_MSG_V2, SHARED_MTP_LOOKUP_MSG, SHARED_MTP_LOOKUP_MSG_V2):
                            if msg_type in _LOOKUP_V2_MSG_TYPES:
                                if len(all_frames) != 7:
                                    raise ValueError("Lookup V2 request must contain exactly 7 frames")
                            elif len(all_frames) < 5:
                                raise ValueError("Lookup request contains too few frames")
                            if (
                                len(all_frames[1]) != _LOOKUP_INT_BYTES_LEN
                                or len(all_frames[3]) != _LOOKUP_INT_BYTES_LEN
                            ):
                                raise ValueError("Lookup request contains a malformed integer field")
                            token_len = int.from_bytes(all_frames[1], byteorder="big")
                            kv_group_ids = self.decoder.decode([all_frames[2]])
                            if not isinstance(kv_group_ids, list) or any(
                                not isinstance(group_id, int) or isinstance(group_id, bool) or group_id < 0
                                for group_id in kv_group_ids
                            ):
                                raise ValueError("Lookup request kv_group_ids must be a list of nonnegative integers")
                            hbm_hit_tokens = int.from_bytes(all_frames[3], byteorder="big")
                            kwargs = {}
                            draft_suffixes = None
                            if msg_type in _LOOKUP_V2_MSG_TYPES:
                                if (
                                    len(all_frames[4]) != _LOOKUP_INT_BYTES_LEN
                                    or len(all_frames[5]) != _LOOKUP_INT_BYTES_LEN
                                ):
                                    raise ValueError("V2 lookup request contains a malformed integer field")
                                hash_block_size = int.from_bytes(all_frames[4], byteorder="big")
                                logical_hash_count = int.from_bytes(all_frames[5], byteorder="big")
                                if hash_block_size <= 0:
                                    raise ValueError("V2 lookup hash_block_size must be positive")
                                worker_hash_block_size = getattr(self.pool_worker, "hash_block_size", None)
                                if (
                                    not isinstance(worker_hash_block_size, int)
                                    or isinstance(worker_hash_block_size, bool)
                                    or worker_hash_block_size <= 0
                                    or hash_block_size != worker_hash_block_size
                                ):
                                    raise ValueError("V2 lookup hash_block_size does not match the pool worker")
                                if hbm_hit_tokens > token_len:
                                    raise ValueError("V2 lookup hbm_hit_tokens exceeds token_len")
                                if logical_hash_count > token_len // hash_block_size:
                                    raise ValueError("V2 lookup logical_hash_count exceeds token_len")
                                omitted_hashes = min(hbm_hit_tokens // hash_block_size, logical_hash_count)
                                payload = self.decoder.decode(all_frames[6:])
                                if msg_type == SHARED_MTP_LOOKUP_MSG_V2:
                                    if not isinstance(payload, (list, tuple)) or len(payload) != 2:
                                        raise ValueError("Shared MTP V2 payload must contain hashes and suffixes")
                                    hashes_str, draft_suffixes = payload
                                else:
                                    hashes_str = payload
                                if not isinstance(hashes_str, list) or any(
                                    not isinstance(hash_str, str) for hash_str in hashes_str
                                ):
                                    raise ValueError("Lookup request hashes must be a list of strings")
                                if draft_suffixes is not None and (
                                    not isinstance(draft_suffixes, (list, tuple))
                                    or any(
                                        not isinstance(suffix, (int, str)) or isinstance(suffix, bool)
                                        for suffix in draft_suffixes
                                    )
                                ):
                                    raise ValueError("Lookup draft_suffixes must be a list of integers or strings")
                                if len(hashes_str) != logical_hash_count - omitted_hashes:
                                    raise ValueError("V2 lookup suffix length does not match its logical coordinates")
                                if draft_suffixes is not None:
                                    kwargs["draft_suffixes"] = draft_suffixes
                                logical_hashes = restore_lookup_hashes(
                                    hashes_str,
                                    omitted_hashes=omitted_hashes,
                                    num_hashes=logical_hash_count,
                                )
                                logger.debug(
                                    "KV pool lookup V2 token_len=%d hbm_tokens=%d hash_block_size=%d "
                                    "logical_hashes=%d omitted_hashes=%d suffix_hashes=%d draft_suffixes=%d",
                                    token_len,
                                    hbm_hit_tokens,
                                    hash_block_size,
                                    logical_hash_count,
                                    omitted_hashes,
                                    len(hashes_str),
                                    len(draft_suffixes) if draft_suffixes is not None else 0,
                                )
                            else:
                                payload = self.decoder.decode(all_frames[4:])
                                if msg_type == SHARED_MTP_LOOKUP_MSG:
                                    if not isinstance(payload, (list, tuple)) or len(payload) != 2:
                                        raise ValueError("Shared MTP lookup payload must contain hashes and suffixes")
                                    hashes_str, draft_suffixes = payload
                                    kwargs["draft_suffixes"] = draft_suffixes
                                else:
                                    hashes_str = payload
                                if not isinstance(hashes_str, list) or any(
                                    not isinstance(hash_str, str) for hash_str in hashes_str
                                ):
                                    raise ValueError("Lookup request hashes must be a list of strings")
                                if draft_suffixes is not None and (
                                    not isinstance(draft_suffixes, (list, tuple))
                                    or any(
                                        not isinstance(suffix, (int, str)) or isinstance(suffix, bool)
                                        for suffix in draft_suffixes
                                    )
                                ):
                                    raise ValueError("Lookup draft_suffixes must be a list of integers or strings")
                                logical_hashes = hashes_str
                                logger.debug(
                                    "KV pool lookup legacy token_len=%d hbm_tokens=%d hashes=%d draft_suffixes=%d",
                                    token_len,
                                    hbm_hit_tokens,
                                    len(hashes_str),
                                    len(draft_suffixes) if draft_suffixes is not None else 0,
                                )
                            result = self.pool_worker.lookup_scheduler(
                                token_len,
                                logical_hashes,
                                kv_group_ids,
                                use_layerwise=False,
                                hbm_hit_tokens=hbm_hit_tokens,
                                **kwargs,
                            )
                            logger.debug(
                                "KV pool lookup response token_len=%d groups=%s hit_tokens=%d",
                                token_len,
                                kv_group_ids,
                                result.hit_length,
                            )
                            response = self.encoder.encode((result.hit_length, result.tail_key_boundaries))
                        elif msg_type == DESCRIBE_SHARED_GROUPS_MSG:
                            shared = self.pool_worker.shared_pool
                            if shared is None:
                                raise ValueError("Shared pool is not enabled")
                            groups = (
                                shared.describe_groups(int(all_frames[1]))
                                if len(all_frames) > 1
                                else shared.describe_groups()
                            )
                            response = [json.dumps(groups).encode()]
                        elif msg_type == RESET_MSG:
                            self.pool_worker.reset_store()
                            logger.info("AscendStore reset via remove_all succeeded.")
                            response = [RESP_OK]
                        else:
                            logger.warning("LookupKeyServer received unknown msg_type (len=%d)", len(msg_type))
                            response = [RESP_ERR]
                    except Exception as e:
                        logger.error("Error handling lookup request: %s", type(e).__name__)
                        response = [RESP_ERR]

                    try:
                        self.socket.send_multipart(response)
                    except zmq.ZMQError:  # type: ignore[attr-defined]
                        if self.running:
                            logger.exception("Failed to send KV pool lookup response")
                        break
            finally:
                self.socket.close(linger=0)
                self.ctx.term()

        self.thread = threading.Thread(target=process_request, daemon=True)
        self.thread.start()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.running = False
        self.thread.join()
