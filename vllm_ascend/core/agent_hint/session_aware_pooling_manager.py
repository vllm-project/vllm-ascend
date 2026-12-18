# ruff: noqa: E501, G004
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.logger import logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.agent_hint_manager import AgentHintManagerContext
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import Request

from vllm_ascend.ascend_config import AgentHintConfig
from vllm_ascend.core.agent_hint.params import get_agent_hint_params
from vllm_ascend.core.agent_hint.session_event_listener import SessionEventListener


@dataclass
class SPMConfig:
    """SPM 配置"""

    # Keep-Alive 配置
    enable_keep_alive: bool = True  # 是否启用 Keep-Alive
    keep_alive_interval: int = 60  # Keep-Alive 刷新间隔（秒）
    max_keys_per_cycle: int = 1024  # 每轮最多刷新的 key 数

    # 预取配置
    enable_prefetch: bool = True  # 是否启用主动预取
    prefetch_max_queue_size: int = 16  # 预取队列最大长度
    prefetch_block_reserve: int = 8  # 为预取保留的空闲 block 数量
    prefetch_chunk_size: int = 2048  # 预取降级时的粒度（token 数），向下按此单位截断


@dataclass
class PrefetchRequest:
    """预取请求描述"""

    session_id: str
    request_id: str  # 关联的请求 ID
    block_hashes: list[BlockHash]  # 需要预取的 block hash 列表
    token_len: int  # 需要预取的 token 数量
    created_at: float  # 创建时间
    dest_block_ids: tuple[list[int], ...] | list[int] | list[list[int]] | None  # 待搬入block ids
    priority: int = 0  # 优先级（0=最高，由 manage_request 触发）
    vllm_cache_tokens: int = 0  # 本地已命中、无需从 KV pool 拉取的 token 数


class PoolingCacheController:
    """控制远端offload和evict"""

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
        logger.warning(f"SPM.PoolingCacheController: token_len: {token_len}, block_hashes-len:{len(block_hashes)}")
        self.connector.remove(token_len, block_hashes, lazy)


class SessionKeyTracker:
    """跟踪每个 session 写入远端存储的 PoolKey"""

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
            logger.warning(f"SessionKeyTracker.add_hashes: invalid block_hashes: {block_hashes}")
            return
        with self._lock:
            self._session_hashes[session_id] = block_hashes
            logger.debug(f"SessionKeyTracker.add_hashes: session_id: {session_id}, block_hashes saved: {block_hashes}")

    def remove_hashes(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> int:
        removed_nums = 0
        with self._lock:
            # 异常处理
            if session_id is None:
                logger.warning("SessionKeyTracker.remove_hash: session_id cannot be None")
                return removed_nums
            if block_hashes is None:
                logger.warning(f"SessionKeyTracker.remove_hash: invalid block_hashes {block_hashes}")
                return removed_nums
            list_hashes = self._session_hashes.get(session_id, [])
            if not set(block_hashes).issubset(set(list_hashes)):
                logger.debug(
                    f"SessionKeyTracker.remove_hash: invalid block_hashes {block_hashes} or invalid session_id: {session_id}"
                )
                return removed_nums

            list_hashes = self._session_hashes.pop(session_id, [])
            removed_nums = len(list_hashes)
            logger.debug(
                f"SessionKeyTracker.remove_hash: session_id: {session_id}, block_hashes removed: {list_hashes}"
            )
        return removed_nums


class KVCacheKeepAliveThread(threading.Thread):
    """周期性刷新活跃 session 的远端 KV cache LRU 位置"""

    def __init__(
        self,
        connector: KVConnectorBase_V1,
        session_key_tracker: SessionKeyTracker,
        interval: int = 60,  # 刷新间隔（秒）
        block_size: int = 0,
    ):
        super().__init__(daemon=True, name="KVCacheKeepAliveThread")
        self.connector = connector
        self.tracker = session_key_tracker
        self.interval = interval
        self._stopped = threading.Event()
        self.block_size = block_size

    def run(self):
        # TODO: max keys改为chunk发送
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
                logger.info(
                    "KVCacheKeepAliveThread: all blocks numbers: %d, hints block numbers: %d",
                    all_block_nums,
                    hints_block_nums,
                )
            except Exception as e:
                logger.error("Keep-alive thread error: %s", e)

    def stop(self):
        self._stopped.set()


class SessionAwarePoolingManager(SessionEventListener):
    """Session-Aware Pooling Manager — 池化场景下的 session 感知管理

    实现 SessionEventListener 协议，注册为 SAM 的事件监听器。
    持有 SessionKeyTracker 和 KVCacheKeepAliveThread。
    """

    # TODO：获取block hash，及其他meta信息计算 pool key
    # TODO：SAM定期向SPM写入需要保护的hash，暴露增加、删除
    # TODO：检查ttl接口是否正确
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

        # SessionKeyTracker — PoolKey 跟踪
        self.key_tracker = SessionKeyTracker()

        # Keep-Alive 线程
        self.keep_alive_thread: KVCacheKeepAliveThread | None = None

        # 预取队列
        self.prefetch_waiting_queue: list[PrefetchRequest] = []

        # 进行预取中的队列
        self.prefetch_running_queue: list[Request] = []

        self.block_size = hash_block_size

    def start(self) -> None:
        """初始化PoolingCacheController模块, 启动 Keep-Alive 线程"""
        if self.config.enable_keep_alive and self.connector is not None:
            # TODO: 修改线程入口
            self.keep_alive_thread = KVCacheKeepAliveThread(
                connector=self.connector,
                session_key_tracker=self.key_tracker,
                interval=self.config.keep_alive_interval,
                block_size=self.block_size,
            )
            self.keep_alive_thread.start()
            logger.info("Keep-alive thread start.")
            # 初始化PoolingCacheController

    def stop(self) -> None:
        """停止 Keep-Alive 线程"""
        if self.keep_alive_thread is not None:
            self.keep_alive_thread.stop()
            logger.info("Keep-alive thread stop.")

    # --- SessionEventListener 实现 ---

    # 可以通过ascend的pool_worker的回调函数来调用key_tracker.add_keys
    def on_session_blocks_protected(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        """block 保护"""
        self.key_tracker.add_hashes(session_id, block_hashes)

    def on_session_evicted(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        """session evict 时清理 block 记账。"""
        self.key_tracker.remove_hashes(session_id, block_hashes)

    # --- 调度循环集成 ---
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
            hint = get_agent_hint_params(prefetch_req)
            logger.warning(
                "Session %s has no allocated blocks, skipping prefetch",
                hint.session_id if hint else None,
            )
            return

        # 通过 KVPoolScheduler 注入 prefetch metadata
        self.connector.connector_scheduler.add_prefetch_request(prefetch_req, matched_tokens)

    def _get_block_pool_keys(self, block_id: int) -> list[str]:
        """通过 block_id 查找对应的 PoolKey（需要从 KVCacheManager 获取 block_hash）"""
        # block_id → block_hash → PoolKey
        # 这需要在 block 分配时建立映射，或通过 block_pool.blocks[block_id]._block_hash 间接获取
        # 实现时需要与 KVCacheManager/AscendStoreConnector 协调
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
        """prefetch 操作时创建预取请求"""
        if not self.config.enable_prefetch:
            return True
        if block_hashes is None:
            logger.warning("block_hashes can not be None")
            return True
        token_len = len(block_hashes) * self.block_size
        logger.debug(
            f"calling cb func on_context_management_prefetch with session {session_id} block_hashes {block_hashes} "
            f"token_len {token_len}"
        )
        logger.debug(f"SessionAwarePoolingManager.on_context_management_prefetch: token_len: {token_len}")
        logger.debug(f"SessionAwarePoolingManager.on_context_management_prefetch: block_hashes: {block_hashes}")
        logger.debug(
            f"SessionAwarePoolingManager.on_context_management_prefetch: block_hashes_len: {len(block_hashes)}"
        )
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
            logger.debug(
                f"SessionAwarePoolingManager.on_context_management_prefetch: prefetch_waiting_queue added PrefetchRequest: {PrefetchRequest}"
            )
            return True
        else:
            logger.warning(
                f"prefetch queue is reaching the max queue size {self.config.prefetch_max_queue_size} "
                f"and failed to add to the queue"
            )
            return False

    def on_context_management_offload(
        self,
        block_hashes: list[BlockHash] = None,
    ):
        pass

    def _query_local_hit(self, prefetch_req: "PrefetchRequest") -> tuple[KVCacheBlocks, int, list[BlockHash]]:
        """查本地 HBM 命中，返回 (local_blocks, local_computed_tokens, local_hit_block_hashes)。"""
        hash_block_size = self.block_size
        local_hit_req = self._build_prefetch_req(prefetch_req, prefetch_req.token_len + 1, prefetch_req.block_hashes)
        local_blocks, local_computed_tokens, _ = self.kv_cache_manager.get_computed_blocks(local_hit_req)

        local_hit_block_hashes = []
        if local_computed_tokens > 0:
            local_hit_block_hashes = prefetch_req.block_hashes[: int(local_computed_tokens / hash_block_size)]
        logger.info(f"prefetch req: local hit tokens num {local_computed_tokens} of total {prefetch_req.token_len}")
        return local_blocks, local_computed_tokens, local_hit_block_hashes

    def _query_remote_hit(
        self, prefetch_req: "PrefetchRequest", local_computed_tokens: int
    ) -> tuple[int, list[BlockHash]]:
        """查远端命中（扣除本地已命中部分），返回 (external_tokens, external_block_hashes)。"""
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
        """构建预取 Request（公共构造，全量/降级/本地探测共用）。

        Args:
            num_tokens: prompt_token_ids 占位数（用 [0] 填充）。
            block_hashes: 挂到 req.block_hashes 的 hash 列表。
        """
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
        """尝试分配 KV block，成功返回 blocks，失败返回 None。"""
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
        """全量放不下时按 chunk_size 向下阶梯截断 ext_tokens 重试分配。

        返回 (实际 ext_tokens, 对应 total_hit_block_hashes, 构建的 req, 分配的 blocks)；
        都放不下时 ext_tokens=0、req=None、blocks=None。
        """
        hash_block_size = self.block_size
        chunk = self.config.prefetch_chunk_size
        logger.warning(
            f"PREFETCH degrade session={prefetch_req.session_id} "
            f"ext_tokens={ext_tokens} local_tokens={local_computed_tokens} chunk={chunk}"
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
                logger.info(
                    f"PREFETCH degrade_ok session={prefetch_req.session_id} "
                    f"ext_tokens={cur_ext} local_tokens={local_computed_tokens}"
                )
                return cur_ext, deg_hashes, req, blocks
            cur_ext -= chunk
        logger.warning(f"PREFETCH abort session={prefetch_req.session_id} reason=no_capacity_or_remote_hit")
        return 0, [], None, None

    def process_prefetch_req(self, num_unfinished_requests: int) -> list[tuple[str, list[BlockHash]]]:
        """处理预取请求，返回 [(session_id, prefetched_block_hashes), ...] 供 SAM 更新 SSM。"""
        prefetch_results: list[tuple[str, list[BlockHash]]] = []
        # 处理上一轮次prefetch
        for i in range(0, len(self.prefetch_running_queue)):
            free_prefetch_running_req = self.prefetch_running_queue[i]
            free_hint = get_agent_hint_params(free_prefetch_running_req)
            logger.info(
                f"free prefetch request {free_prefetch_running_req.request_id} and session id {free_hint.session_id if free_hint else None}"
            )
            self.kv_cache_manager.free(free_prefetch_running_req)
        self.prefetch_running_queue = []

        # 处理当前轮次prefetch请求
        hash_block_size = self.block_size
        process_prefetch_count = 0
        for i in range(0, len(self.prefetch_waiting_queue)):
            try:
                tmp_prefetch_req = self.prefetch_waiting_queue[i]
                process_prefetch_count += 1

                # 1. 查本地 + 远端命中
                local_blocks, local_computed_tokens, local_hit_block_hashes = self._query_local_hit(tmp_prefetch_req)
                ext_tokens, ext_block_hashes = self._query_remote_hit(tmp_prefetch_req, local_computed_tokens)
                logger.info(
                    f"processing prefetch request {tmp_prefetch_req.request_id} "
                    f"session_id {tmp_prefetch_req.session_id} "
                    f"total_external_matched_tokens {ext_tokens} "
                    f"local_computed_tokens {local_computed_tokens}"
                )

                if ext_tokens + local_computed_tokens == 0:
                    continue

                # 纯本地命中：KV 已在 HBM，无需分配/搬运，跳过。
                if ext_tokens == 0:
                    logger.info(
                        f"PREFETCH local_only session={tmp_prefetch_req.session_id} "
                        f"local_tokens={local_computed_tokens}"
                    )
                    prefetch_results.append((tmp_prefetch_req.session_id, local_hit_block_hashes))
                    continue

                # 2. 构建请求并尝试全量分配
                total_hit_block_hashes = local_hit_block_hashes + ext_block_hashes
                tmp_req = self._build_prefetch_req(
                    tmp_prefetch_req, ext_tokens + local_computed_tokens, total_hit_block_hashes
                )
                new_blocks = self._try_allocate(tmp_req, ext_tokens, local_computed_tokens, local_blocks)

                # 3. 全量放不下 -> 降级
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

                # 4. 分配成功，记录结果并提交搬运
                tmp_prefetch_req.dest_block_ids = self.kv_cache_manager.get_blocks(
                    tmp_prefetch_req.request_id
                ).get_block_ids()
                tmp_prefetch_req.token_len = len(total_hit_block_hashes) * hash_block_size
                tmp_prefetch_req.vllm_cache_tokens = local_computed_tokens
                self._submit_prefetch_to_scheduler(tmp_prefetch_req, ext_tokens + local_computed_tokens)
                prefetch_results.append((tmp_prefetch_req.session_id, total_hit_block_hashes))
                self.prefetch_running_queue.append(tmp_req)
                logger.debug(f"new_blocks is {new_blocks} ids {tmp_prefetch_req.dest_block_ids}")
            except Exception as e:
                logger.error("Prefetch failed for request %s: %s", tmp_prefetch_req.request_id, e)
                traceback.print_exc()
        # update prefetch queue
        self.prefetch_waiting_queue = self.prefetch_waiting_queue[process_prefetch_count:]
        if num_unfinished_requests == 0 and len(self.prefetch_running_queue) > 0:
            company_req = Request(
                request_id="prefetch_company_request",
                prompt_token_ids=[0] * 1,
                sampling_params=SamplingParams.from_optional(max_tokens=1),
                pooling_params=None,
                is_prefetch_req=True,
            )
            self._add_request(company_req)
            logger.info(
                f"adding company req for unfinish req {num_unfinished_requests} and prefetch count {len(self.prefetch_running_queue)}"
            )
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
            logger.warning(f"Unsupported num_cache_levels={self.num_cache_levels}")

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
    # 预取降级粒度取 max_num_batched_tokens（即 --max-num-batched-tokens），
    # 与 scheduler 的 chunked prefill 粒度对齐。
    chunk_size = context.vllm_config.scheduler_config.max_num_batched_tokens
    spm_config = SPMConfig(prefetch_chunk_size=chunk_size)
    logger.info(f"Init SPM with prefetch_chunk_size={chunk_size}")
    agent_hint_config = AgentHintConfig.from_vllm_config(context.vllm_config)
    backend = extra_config.get("backend")
    if backend == "mooncake":
        logger.info(f"Init session aware pooling manager for pooling backend {backend}")
        return SessionAwarePoolingManager(
            context.kv_cache_manager, context.add_request, context.connector, context.hash_block_size, spm_config
        )
    elif backend == "memcache":
        logger.info(f"Init session aware pooling manager for pooling backend {backend}")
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
