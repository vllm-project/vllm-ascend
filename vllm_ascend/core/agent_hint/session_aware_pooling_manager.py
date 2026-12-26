import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.logger import logger
from vllm.sampling_params import SamplingParams
from vllm_ascend.patch.platform.patch_agent_hint import AgentHintManagerContext
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import Request

from vllm_ascend.ascend_config import AgentHintConfig
from vllm_ascend.core.agent_hint.session_event_listener import SessionEventListener


@dataclass
class SPMConfig:
    """Remote pooling and prefetch configuration."""

    enable_keep_alive: bool = True
    keep_alive_interval: int = 60
    max_keys_per_cycle: int = 1024

    enable_prefetch: bool = True
    prefetch_max_queue_size: int = 16
    prefetch_block_reserve: int = 8
    prefetch_chunk_size: int = 2048


@dataclass
class PrefetchRequest:
    """Description of a remote prefetch request."""

    session_id: str
    request_id: str
    block_hashes: list[BlockHash]
    token_len: int
    created_at: float
    dest_block_ids: tuple[list[int], ...] | list[int] | list[list[int]] | None
    priority: int = 0
    vllm_cache_tokens: int = 0


class PoolingCacheController:
    """Control remote offload and eviction."""

    def __init__(
        self,
        connector: KVConnectorBase_V1,
        block_size: int = 0,
    ):
        self.connector = connector
        self.block_size = block_size

    def remove(
        self,
        block_hashes: list[BlockHash],
        lazy: bool = False,
    ) -> None:
        if not block_hashes:
            return
        token_len = self.block_size * len(block_hashes)
        self.connector.remove(token_len, block_hashes, lazy)


class SessionKeyTracker:
    """Track remote pool keys written for each session."""

    def __init__(self):
        self._session_hashes: dict[str, list[BlockHash]] = {}
        self._lock = threading.Lock()

    def get_dicts(self) -> dict[str, list[BlockHash]]:
        with self._lock:
            return dict(self._session_hashes)

    def add_hashes(
        self,
        session_id: str,
        block_hashes: list[BlockHash],
    ) -> None:
        if block_hashes is None or len(block_hashes) == 0:
            return
        with self._lock:
            self._session_hashes[session_id] = block_hashes

    def remove_hashes(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> int:
        removed_nums = 0
        with self._lock:
            if session_id is None:
                logger.warning("SessionKeyTracker: session_id is required for remove_hash")
                return removed_nums
            if block_hashes is None:
                logger.warning("SessionKeyTracker: invalid block_hashes=%s", block_hashes)
                return removed_nums
            list_hashes = self._session_hashes.get(session_id, [])
            if not set(block_hashes).issubset(set(list_hashes)):
                return removed_nums

            list_hashes = self._session_hashes.pop(session_id, [])
            removed_nums = len(list_hashes)
        return removed_nums


class KVCacheKeepAliveThread(threading.Thread):
    """Periodically refresh remote KV cache LRU positions for active sessions."""

    def __init__(
        self,
        connector: KVConnectorBase_V1,
        session_key_tracker: SessionKeyTracker,
        interval: int = 60,
        block_size: int = 0,
    ):
        super().__init__(daemon=True, name="KVCacheKeepAliveThread")
        self.connector = connector
        self.tracker = session_key_tracker
        self.interval = interval
        self._stopped = threading.Event()
        self.block_size = block_size

    def run(self):
        while not self._stopped.wait(self.interval):
            try:
                dict_hashes = self.tracker.get_dicts()
                if not dict_hashes:
                    continue
                hints_block_nums = 0
                all_block_nums = 0
                for session_id, hashes in dict_hashes.items():
                    nums = len(hashes)
                    all_block_nums = all_block_nums + nums
                    token_len = self.block_size * nums
                    res = self.connector.look_up_keys(token_len, hashes)
                    hints_block_nums = hints_block_nums + res // self.block_size
                logger.debug(
                    "KVCacheKeepAliveThread: total_blocks=%d hint_blocks=%d",
                    all_block_nums,
                    hints_block_nums,
                )
            except Exception as e:
                logger.error("Keep-alive thread error: %s", e)

    def stop(self):
        self._stopped.set()


class SessionAwarePoolingManager(SessionEventListener):
    """Coordinate remote pooling, keep-alive, and prefetch for session-aware caching."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        add_request: Callable[[Request], None],
        connector: KVConnectorBase_V1 | None = None,
        hash_block_size: int = 0,
        config: SPMConfig | None = None,
    ):
        self.kv_cache_manager = kv_cache_manager
        self._add_request = add_request
        self.connector = connector
        self.config = config or SPMConfig()

        self.key_tracker = SessionKeyTracker()

        self.keep_alive_thread: KVCacheKeepAliveThread | None = None

        self.prefetch_waiting_queue: list[PrefetchRequest] = []

        self.prefetch_running_queue: list[Request] = []

        # Connector state is removed by request ID when a company request
        # finishes, so later prefetch rounds must never reuse the same ID.
        self._company_request_seq = 0

        self.block_size = hash_block_size

    def start(self) -> None:
        """Start remote pooling helpers."""
        if self.config.enable_keep_alive and self.connector is not None:
            self.keep_alive_thread = KVCacheKeepAliveThread(
                connector=self.connector,
                session_key_tracker=self.key_tracker,
                interval=self.config.keep_alive_interval,
                block_size=self.block_size,
            )
            self.keep_alive_thread.start()
            logger.info("Keep-alive thread start.")

    def stop(self) -> None:
        """Stop the keep-alive thread."""
        if self.keep_alive_thread is not None:
            self.keep_alive_thread.stop()
            logger.info("Keep-alive thread stop.")

    def on_session_blocks_protected(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        """Protect remote blocks associated with a session."""
        self.key_tracker.add_hashes(session_id, block_hashes)

    def on_session_evicted(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        """Remove remote block accounting for an evicted session."""
        self.key_tracker.remove_hashes(session_id, block_hashes)

    def _lookup_remote_cache(self, block_hashes: list[BlockHash], token_len: int) -> int:
        res = self.connector.connector_scheduler.get_lookup_client().lookup(
            token_len,
            block_hashes,
            self.connector.connector_scheduler.kv_cache_group_ids,
        )
        return res.hit_length

    def _submit_prefetch_to_scheduler(self, prefetch_req, matched_tokens):
        block_ids = prefetch_req.dest_block_ids
        if not block_ids:
            logger.warning(
                "Prefetch skipped: session=%s has no allocated blocks",
                prefetch_req.session_id,
            )
            return

        self.connector.connector_scheduler.add_prefetch_request(prefetch_req, matched_tokens)

    def _get_block_pool_keys(self, block_id: int) -> list[str]:
        """Resolve remote pool keys for physical block IDs."""
        # block_id -> block_hash -> PoolKey
        return []

    def on_session_ttl_expired(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] | None = None,
    ) -> int:
        return self.key_tracker.remove_hashes(session_id, block_hashes)

    def on_context_management_prefetch(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] = None,
    ) -> bool:
        """Create and queue a prefetch request."""
        if not self.config.enable_prefetch:
            return True
        if block_hashes is None:
            logger.warning("Prefetch block_hashes cannot be None")
            return True
        token_len = len(block_hashes) * self.block_size
        request = PrefetchRequest(
            session_id=session_id,
            request_id=f"__prefetch_{session_id}_{time.monotonic():.0f}",
            block_hashes=block_hashes,
            token_len=token_len,
            priority=0,
            created_at=time.monotonic(),
            dest_block_ids=None,
        )
        if len(self.prefetch_waiting_queue) < self.config.prefetch_max_queue_size:
            self.prefetch_waiting_queue.append(request)
            return True
        else:
            logger.warning(
                "Prefetch queue full: max_size=%s",
                self.config.prefetch_max_queue_size,
            )
            return False

    def on_context_management_offload(
        self,
        block_hashes: list[BlockHash] = None,
    ):
        pass

    def _query_local_hit(self, prefetch_req: "PrefetchRequest") -> tuple[KVCacheBlocks, int, list[BlockHash]]:
        """Query local HBM hits."""
        hash_block_size = self.block_size
        local_hit_req = self._build_prefetch_req(prefetch_req, prefetch_req.token_len + 1, prefetch_req.block_hashes)
        local_blocks, local_computed_tokens, _ = self.kv_cache_manager.get_computed_blocks(local_hit_req)

        local_hit_block_hashes = []
        if local_computed_tokens > 0:
            local_hit_block_hashes = prefetch_req.block_hashes[: int(local_computed_tokens / hash_block_size)]
        logger.debug("Prefetch local hit: tokens=%s total=%s", local_computed_tokens, prefetch_req.token_len)
        return local_blocks, local_computed_tokens, local_hit_block_hashes

    def _query_remote_hit(
        self, prefetch_req: "PrefetchRequest", local_computed_tokens: int
    ) -> tuple[int, list[BlockHash]]:
        """Query remote hits excluding locally available tokens."""
        hash_block_size = self.block_size
        if local_computed_tokens == prefetch_req.token_len:
            return 0, []
        matched_tokens = self._lookup_remote_cache(
            block_hashes=prefetch_req.block_hashes,
            token_len=hash_block_size * len(prefetch_req.block_hashes),
        )
        if matched_tokens <= local_computed_tokens:
            return 0, []
        ext_tokens = matched_tokens - local_computed_tokens
        local_block_num = int(local_computed_tokens / hash_block_size)
        ext_block_num = int(matched_tokens / hash_block_size)
        ext_block_hashes = prefetch_req.block_hashes[local_block_num:ext_block_num]
        return ext_tokens, ext_block_hashes

    def _build_prefetch_req(
        self,
        prefetch_req: "PrefetchRequest",
        num_tokens: int,
        block_hashes: list[BlockHash],
    ) -> Request:
        """Build a request used for prefetch and cache probing."""
        req = Request(
            request_id=prefetch_req.request_id,
            agent_hint={"session_id": prefetch_req.session_id},
            prompt_token_ids=[0] * num_tokens,
            sampling_params=SamplingParams.from_optional(),
            pooling_params=None,
            is_prefetch_req=True,
        )
        req.block_hashes = block_hashes
        return req

    def _try_allocate(
        self, req: Request, ext_tokens: int, local_computed_tokens: int, local_blocks: KVCacheBlocks
    ) -> KVCacheBlocks | None:
        """Allocate KV blocks, returning None when capacity is insufficient."""
        return self.kv_cache_manager.allocate_slots(
            req,
            num_new_tokens=max(ext_tokens, 1),
            num_new_computed_tokens=local_computed_tokens,
            new_computed_blocks=local_blocks,
        )

    def _degrade_and_allocate(
        self,
        prefetch_req: "PrefetchRequest",
        ext_tokens: int,
        local_computed_tokens: int,
        local_hit_block_hashes: list[BlockHash],
        ext_block_hashes: list[BlockHash],
        local_blocks: KVCacheBlocks,
    ) -> tuple[int, list[BlockHash], Request | None, KVCacheBlocks | None]:
        """Reduce the prefetch length until its KV blocks can be allocated."""
        hash_block_size = self.block_size
        chunk = self.config.prefetch_chunk_size
        logger.warning(
            "Prefetch degraded: session=%s external_tokens=%s local_tokens=%s chunk=%s",
            prefetch_req.session_id,
            ext_tokens,
            local_computed_tokens,
            chunk,
        )
        cur_ext = (ext_tokens // chunk) * chunk
        while cur_ext > 0:
            deg_block_num = int(cur_ext / hash_block_size)
            deg_hashes = local_hit_block_hashes + ext_block_hashes[:deg_block_num]
            required_tokens = cur_ext + local_computed_tokens
            matched_tokens = self._lookup_remote_cache(
                block_hashes=deg_hashes,
                token_len=len(deg_hashes) * hash_block_size,
            )
            if matched_tokens < required_tokens:
                cur_ext -= chunk
                continue
            req = self._build_prefetch_req(prefetch_req, required_tokens, deg_hashes)
            blocks = self._try_allocate(req, cur_ext, local_computed_tokens, local_blocks)
            if blocks:
                return cur_ext, deg_hashes, req, blocks
            cur_ext -= chunk
        logger.warning("Prefetch aborted: session=%s reason=no_capacity_or_remote_hit", prefetch_req.session_id)
        return 0, [], None, None

    def process_prefetch_req(self, num_unfinished_requests: int) -> list[tuple[str, list[BlockHash]]]:
        """Process prefetch requests and return completed hashes by session."""
        prefetch_results: list[tuple[str, list[BlockHash]]] = []
        for i in range(0, len(self.prefetch_running_queue)):
            free_prefetch_running_req = self.prefetch_running_queue[i]
            self.kv_cache_manager.free(free_prefetch_running_req)
        self.prefetch_running_queue = []

        hash_block_size = self.block_size
        process_prefetch_count = 0
        for i in range(0, len(self.prefetch_waiting_queue)):
            try:
                tmp_prefetch_req = self.prefetch_waiting_queue[i]
                process_prefetch_count += 1

                local_blocks, local_computed_tokens, local_hit_block_hashes = self._query_local_hit(tmp_prefetch_req)
                ext_tokens, ext_block_hashes = self._query_remote_hit(tmp_prefetch_req, local_computed_tokens)
                logger.debug(
                    "Prefetch processing request=%s session=%s external_tokens=%s local_tokens=%s",
                    tmp_prefetch_req.request_id,
                    tmp_prefetch_req.session_id,
                    ext_tokens,
                    local_computed_tokens,
                )

                if ext_tokens + local_computed_tokens == 0:
                    continue

                if ext_tokens == 0:
                    prefetch_results.append((tmp_prefetch_req.session_id, local_hit_block_hashes))
                    continue

                total_hit_block_hashes = local_hit_block_hashes + ext_block_hashes
                tmp_req = self._build_prefetch_req(
                    tmp_prefetch_req, ext_tokens + local_computed_tokens, total_hit_block_hashes
                )
                new_blocks = self._try_allocate(tmp_req, ext_tokens, local_computed_tokens, local_blocks)

                if not new_blocks:
                    ext_tokens, total_hit_block_hashes, tmp_req, new_blocks = self._degrade_and_allocate(
                        tmp_prefetch_req,
                        ext_tokens,
                        local_computed_tokens,
                        local_hit_block_hashes,
                        ext_block_hashes,
                        local_blocks,
                    )
                    if not new_blocks:
                        break

                tmp_prefetch_req.dest_block_ids = self.kv_cache_manager.get_blocks(
                    tmp_prefetch_req.request_id
                ).get_block_ids()
                tmp_prefetch_req.token_len = len(total_hit_block_hashes) * hash_block_size
                tmp_prefetch_req.vllm_cache_tokens = local_computed_tokens
                self._submit_prefetch_to_scheduler(tmp_prefetch_req, ext_tokens + local_computed_tokens)
                prefetch_results.append((tmp_prefetch_req.session_id, total_hit_block_hashes))
                self.prefetch_running_queue.append(tmp_req)
            except Exception:
                logger.exception("Prefetch failed request=%s", tmp_prefetch_req.request_id)
        # update prefetch queue
        self.prefetch_waiting_queue = self.prefetch_waiting_queue[process_prefetch_count:]
        if num_unfinished_requests == 0 and len(self.prefetch_running_queue) > 0:
            self._company_request_seq += 1
            company_req = Request(
                request_id=f"prefetch_company_request_{self._company_request_seq}",
                prompt_token_ids=[0] * 1,
                sampling_params=SamplingParams.from_optional(max_tokens=1),
                pooling_params=None,
                is_prefetch_req=True,
            )
            self._add_request(company_req)
        return prefetch_results


class MemcacheSessionAwarePoolingManager(SessionAwarePoolingManager):
    """Session-aware pooling manager for the Memcache backend."""

    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        add_request: Callable[[Request], None],
        connector: KVConnectorBase_V1 | None = None,
        hash_block_size: int | None = None,
        config: SPMConfig | None = None,
        agent_hint_config: AgentHintConfig | None = None,
    ):
        super().__init__(kv_cache_manager, add_request, connector, hash_block_size, config)
        self.pooling_cache_controller = PoolingCacheController(
            connector=self.connector,
            block_size=self.block_size,
        )
        self.num_cache_levels = (
            agent_hint_config.num_cache_levels if agent_hint_config is not None else AgentHintConfig().num_cache_levels
        )

    def on_session_evicted(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        super().on_session_evicted(session_id, block_hashes)
        if self.num_cache_levels == 2:
            self.on_context_management_offload(block_hashes)
        elif self.num_cache_levels == 3:
            self.pooling_cache_controller.remove(block_hashes, lazy=False)
        else:
            logger.warning("Unsupported num_cache_levels=%s", self.num_cache_levels)

    def on_context_management_offload(
        self,
        block_hashes: list[BlockHash] = None,
    ):
        self.pooling_cache_controller.remove(block_hashes, lazy=True)


def create_session_aware_pooling_manager(
    context: AgentHintManagerContext,
) -> SessionAwarePoolingManager:
    """Create the spm for the mem pool backend."""
    transfer_config = context.vllm_config.kv_transfer_config
    if transfer_config is None:
        raise ValueError("Agent Hint remote cache management requires kv_transfer_config.")
    extra_config = transfer_config.kv_connector_extra_config
    if extra_config.get("use_layerwise", False):
        raise ValueError("Agent Hint remote cache management requires AscendStoreConnector with use_layerwise=false.")
    chunk_size = context.vllm_config.scheduler_config.max_num_batched_tokens
    spm_config = SPMConfig(prefetch_chunk_size=chunk_size)
    logger.info("Init SPM with prefetch_chunk_size=%s", chunk_size)
    agent_hint_config = AgentHintConfig.from_vllm_config(context.vllm_config)
    backend = extra_config.get("backend")
    logger.info("Initializing session-aware pooling manager backend=%s prefetch_chunk_size=%s", backend, chunk_size)
    if backend == "mooncake":
        return SessionAwarePoolingManager(
            context.kv_cache_manager, context.add_request, context.connector, context.hash_block_size, spm_config
        )
    elif backend == "memcache":
        return MemcacheSessionAwarePoolingManager(
            context.kv_cache_manager,
            context.add_request,
            context.connector,
            context.hash_block_size,
            spm_config,
            agent_hint_config,
        )
    else:
        raise ValueError(
            "Agent Hint remote cache management requires kv_connector_extra_config['backend'] "
            f"to be 'mooncake' or 'memcache'; got {backend!r}."
        )
