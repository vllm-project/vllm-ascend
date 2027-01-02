from __future__ import annotations

import json
import threading
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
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

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult, TailKeyBoundary
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import block_hash_to_bytes, block_hash_to_str

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker


# Request token counts are unsigned 32-bit values.
_LOOKUP_INT_BYTES_LEN = 4
SHARED_MTP_LOOKUP_MSG = b"shared_mtp_lookup"


DESCRIBE_SHARED_GROUPS_MSG = b"ascend_shared_groups_v1"


def iter_present_lookup_candidates(store: Any, keys: list[str], variant_counts: list[int]) -> Iterator[int]:
    """Yield a candidate's index when all of its rank keys exist."""
    if not keys:
        return
    values = store.exists(keys)
    if values is None or len(values) != len(keys):
        raise ValueError("Incomplete Store existence response")
    offset = 0
    for index, count in enumerate(variant_counts):
        end = offset + count
        if count and all(value == 1 for value in values[offset:end]):
            yield index
        offset = end


def lookup_partial_hashes(
    coordinator: AscendStoreCoordinator,
    hashes: Sequence[BlockHash],
    token_len: int,
    hbm_hit_tokens: int,
    prefixes: dict[int, list[str]],
    store: Any,
    kv_role: str,
) -> StoreLookupResult:
    """Resolve a recoverable prefix and its page keys for local and RPC lookups."""
    hash_block_size = coordinator.hash_block_size
    hashes = hashes[: token_len // hash_block_size]
    if not hashes:
        return StoreLookupResult(0)
    # Keep absolute hash positions for Core and tail keys. Core marks
    # the local prefix as present even when no external keys remain.
    num_hbm_hashes = hbm_hit_tokens // hash_block_size
    keys: list[str] = []
    candidates, counts = [], []
    for group in coordinator.cacheable_group_ids:
        for index in range(num_hbm_hashes, len(hashes)):
            value = hashes[index]
            digest = block_hash_to_str(value)
            keys.extend(prefix + digest for prefix in prefixes[group])
            candidates.append((group, block_hash_to_bytes(value)))
            counts.append(len(prefixes[group]))
    present = {candidates[i] for i in iter_present_lookup_candidates(store, keys, counts)}
    pool = ExternalCachedBlockPool(
        hash_block_size, present, num_hash_lookahead_tokens=coordinator.num_hash_lookahead_tokens
    )
    # Match _skips_eagle_block_drop for dedicated Prefill so the GDN
    # checkpoint stays recoverable. Under MultiConnector, HBM/GDN use
    # the process-wide roles and this worker sees the AscendStore child role.
    hit, shared_prefix_boundary = coordinator.find_partial_hit_with_boundary(
        hashes,
        token_len,
        pool,
        hbm_hit_tokens=hbm_hit_tokens,
        apply_eagle=kv_role != "kv_producer",
    )
    if hit <= hbm_hit_tokens:
        return StoreLookupResult(hit, shared_prefix_boundary=shared_prefix_boundary)
    boundaries = []
    hit_index = hit // hash_block_size - 1
    for group in coordinator.cacheable_group_ids:
        page = coordinator.group_effective_block_sizes[group]
        # A later key in this page can contain all Attention bytes
        # needed at hit. Mamba managers require an exact state key.
        page_end = min(((hit - 1) // page + 1) * page // hash_block_size, len(hashes))
        for index in range(hit_index, page_end):
            if pool.contains(group, hashes[index]):
                boundaries.append(TailKeyBoundary(group, (index + 1) * hash_block_size))
                break
        else:
            raise ValueError(f"No recoverable tail value for group {group} at {hit}")
    return StoreLookupResult(hit, tuple(boundaries), shared_prefix_boundary=shared_prefix_boundary)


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


class _LookupResponse(msgspec.Struct, array_like=True):
    hit_length: int
    tail_key_boundaries: tuple[TailKeyBoundary, ...]
    shared_prefix_boundary: int = 0


class LookupKeyClient:
    def __init__(self, vllm_config: VllmConfig):
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder(_LookupResponse)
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

        kv_cache_group_ids = kv_cache_group_ids or [0]
        hash_strs = [h.hex() for h in block_hashes]
        hash_frames = self.encoder.encode(hash_strs if draft_suffixes is None else (hash_strs, draft_suffixes))
        kv_group_frames = self.encoder.encode(kv_cache_group_ids)
        all_frames = [
            LOOKUP_MSG if draft_suffixes is None else SHARED_MTP_LOOKUP_MSG,
            token_len.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),
            *kv_group_frames,
            hbm_hit_tokens.to_bytes(_LOOKUP_INT_BYTES_LEN, byteorder="big"),
            *hash_frames,
        ]
        try:
            self.socket.send_multipart(all_frames, copy=False)
            resp = self.socket.recv_multipart()
        except zmq.ZMQError:  # type: ignore[attr-defined]
            logger.exception("KV pool lookup failed; reporting 0 hit tokens")
            self.close()
            return StoreLookupResult(0)

        if resp == [RESP_ERR]:
            logger.error("KV pool lookup returned an error, reporting 0 hit tokens")
            return StoreLookupResult(0)
        decoded = self.decoder.decode(resp)
        return StoreLookupResult(
            decoded.hit_length,
            decoded.tail_key_boundaries,
            decoded.shared_prefix_boundary,
        )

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
                        msg_type = bytes(all_frames[0])
                        if msg_type in (LOOKUP_MSG, SHARED_MTP_LOOKUP_MSG):
                            token_len = int.from_bytes(all_frames[1], byteorder="big")
                            kv_group_ids = self.decoder.decode([all_frames[2]])
                            hbm_hit_tokens = int.from_bytes(all_frames[3], byteorder="big")
                            hashes_str = self.decoder.decode(all_frames[4:])
                            kwargs = {}
                            if msg_type == SHARED_MTP_LOOKUP_MSG:
                                hashes_str, suffixes = hashes_str
                                kwargs["draft_suffixes"] = suffixes
                            result = self.pool_worker.lookup_scheduler(
                                token_len,
                                hashes_str,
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
                            payload: (
                                tuple[int, tuple[TailKeyBoundary, ...]] | tuple[int, tuple[TailKeyBoundary, ...], int]
                            ) = (
                                (result.hit_length, result.tail_key_boundaries, result.shared_prefix_boundary)
                                if result.shared_prefix_boundary
                                else (result.hit_length, result.tail_key_boundaries)
                            )
                            response = self.encoder.encode(payload)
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
                            logger.warning("LookupKeyServer received unknown msg_type: %r", msg_type)
                            response = [RESP_ERR]
                    except Exception as e:
                        logger.error("Error handling lookup request: %s", e)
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
