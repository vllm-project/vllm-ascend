"""ECMemcacheConnector backed by memcache.

Integrate with vLLM through the ec_connector framework without modifying vLLM:
    --ec-transfer-config '{
        "ec_connector": "ECMemcacheConnector",
        "ec_connector_module_path":
            "vllm_ascend.distributed.ec_transfer.ec_memcache_connector",
        "ec_role": "ec_both",
        "ec_connector_extra_config": {
            "recv_buffer_tokens": 8192
        }
    }'

Cache hit rules, adapted from MultiLevelEncoderCacheManager:
  - key = mm_hash (request.mm_features[i].identifier); a hit skips ViT;
  - only a miss runs ViT, then stores the result in memcache under the image's
    mm_hash.

Memcache manages eviction; this connector does not implement an eviction policy.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
)
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import (
    MemcacheBackend,
    MmcDirect,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


MIN_RECV_BUFFER_TOKENS = 2048
DEFAULT_RECV_BUFFER_TOKENS = 8192


def _get_recv_buffer_tokens(vllm_config: "VllmConfig") -> int:
    ec_config = vllm_config.ec_transfer_config
    if ec_config is None:
        raise ValueError("ECMemcacheConnector requires ec_transfer_config")

    recv_buffer_tokens = ec_config.get_from_extra_config("recv_buffer_tokens", DEFAULT_RECV_BUFFER_TOKENS)
    if isinstance(recv_buffer_tokens, bool) or not isinstance(recv_buffer_tokens, int):
        raise ValueError(f"ec_connector_extra_config.recv_buffer_tokens must be an integer, got {recv_buffer_tokens!r}")

    max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if not MIN_RECV_BUFFER_TOKENS <= recv_buffer_tokens <= max_num_batched_tokens:
        raise ValueError(
            "ec_connector_extra_config.recv_buffer_tokens must be between "
            f"{MIN_RECV_BUFFER_TOKENS} and scheduler_config."
            f"max_num_batched_tokens ({max_num_batched_tokens}), "
            f"got {recv_buffer_tokens}"
        )
    return recv_buffer_tokens


def _recv_buffer_width_hint(model_config: Any) -> int:
    """Per-token width used only to size the persistent receive buffer.

    The layout of each loaded value comes from the request (see
    ``_build_get_request_params``), so an underestimate here only routes more
    values through the oversized path; it never reshapes data incorrectly.
    """
    vision_config = getattr(getattr(model_config, "hf_config", None), "vision_config", None)
    out_hidden_size = getattr(vision_config, "out_hidden_size", None)
    deepstack_indexes = getattr(vision_config, "deepstack_visual_indexes", None)
    if out_hidden_size is not None and deepstack_indexes:
        return out_hidden_size * (1 + len(deepstack_indexes))
    return model_config.get_inputs_embeds_size()


@dataclass
class ECMemcacheConnectorMetadata(ECConnectorMetadata):
    # mm_hash -> number of encoder embeddings (rows) of the stored value.
    mm_hashes_need_loads: dict[str, int] = field(default_factory=dict)
    mm_hashes_need_saves: set[str] = field(default_factory=set)


@dataclass
class _GetRequestParam:
    src_idx: int
    key: str
    size: int
    num_tokens: int
    width: int


class ECMemcacheConnector(ECConnectorBase):
    """Encoder cache connector backed by memcache."""

    def __init__(self, vllm_config: "VllmConfig", role: ECConnectorRole) -> None:
        super().__init__(vllm_config=vllm_config, role=role)
        model_config = vllm_config.model_config

        self._model_id: str = model_config.model

        if role == ECConnectorRole.SCHEDULER:
            # This is a metadata-only client of memcache
            self._backend = MemcacheBackend.create_scheduler_client(vllm_config.parallel_config)
            # for statistics
            self._mm_hash_hits: set[str] = set()
            self._mm_hash_hit_count = 0
            self._miss_count = 0
            # for worker
            self._mm_hashes_need_loads: dict[str, int] = {}
            self._mm_hashes_need_saves: set[str] = set()
        elif role == ECConnectorRole.WORKER:
            # Data-plane client for reading and writing embeddings.
            self._backend = MemcacheBackend(vllm_config.parallel_config)
            # Encoder output widths vary by model and modality (vLLM #57904:
            # Qwen3-Omni image 8192 vs audio 2048), and the worker connector is
            # built before the producer measures them. Size the buffer from a
            # hint; each load takes its shape from the request instead.
            self._hidden_dim = _recv_buffer_width_hint(model_config)
            self._dtype = model_config.dtype
            self._elem_size = torch.empty(0, dtype=self._dtype).element_size()
            self._recv_buffer_tokens = _get_recv_buffer_tokens(vllm_config)
            self._recv_buffer = torch.empty(
                self._recv_buffer_tokens,
                self._hidden_dim,
                dtype=self._dtype,
                device="npu",
            )
            self._recv_buffer_reuse_event = None
            self._recv_buffer_registered = False
            self._backend.register_buffer(
                [BufferDescriptor(address=self._recv_buffer.data_ptr(), size_bytes=self._recv_buffer.nbytes)]
            )
            self._recv_buffer_registered = True
            logger.info(
                "Registered EC receive buffer: tokens=%d hidden_dim=%d dtype=%s bytes=%d",
                self._recv_buffer_tokens,
                self._hidden_dim,
                self._dtype,
                self._recv_buffer.nbytes,
            )
            self._save_rank = get_tensor_model_parallel_rank() == 0 and get_pcp_group().rank_in_group == 0
            self._put_executor = (
                ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="ec-put",
                )
                if self._save_rank
                else None
            )
        else:
            raise ValueError(f"Unknown ECConnectorRole: {role}")

        logger.info(
            "ECMemcacheConnector init: role=%s model=%s",
            role,
            self._model_id,
        )

    # ==============================
    # Scheduler-side methods
    # ==============================

    def ensure_cache_available(self, request: "Request", num_computed_tokens: int) -> bool:
        seen_mm_hashes_in_current_request: list[str] = []
        for feature in request.mm_features:
            position = feature.mm_position
            # Inputs before num_computed_tokens are already in the KV cache.
            if position.offset + position.length <= num_computed_tokens:
                continue
            current_image_mm_hash = feature.identifier
            if (
                current_image_mm_hash in self._mm_hash_hits
                or current_image_mm_hash in seen_mm_hashes_in_current_request
            ):
                continue
            seen_mm_hashes_in_current_request.append(current_image_mm_hash)

        exists_res = (
            self._backend.exists(seen_mm_hashes_in_current_request) if seen_mm_hashes_in_current_request else []
        )
        if seen_mm_hashes_in_current_request:
            if not exists_res:
                logger.debug("EC memcache exists failed: keys=%r", seen_mm_hashes_in_current_request)
                # If no exists_res returned, fill exists_res with zeros, which means all keys are not exist
                exists_res = [0] * len(seen_mm_hashes_in_current_request)
        for current_image_mm_hash, existed in zip(seen_mm_hashes_in_current_request, exists_res):
            if existed == 1:
                self._mm_hash_hits.add(current_image_mm_hash)
                self._mm_hash_hit_count += 1
                logger.debug("Current mm_hash=%s is available in memcache", current_image_mm_hash)
        return True

    def has_cache_item(self, identifier: str) -> bool:
        if identifier in self._mm_hash_hits:
            return True
        # Fall back to a direct L1 lookup for paths not covered by
        # ensure_cache_available, such as continued chunk scheduling.
        if self._backend.exists([identifier]) == [1]:
            self._mm_hash_hits.add(identifier)
            self._mm_hash_hit_count += 1
            logger.debug("Current mm_hash=%s hits in memcache", identifier)
            return True
        return False

    def update_state_after_alloc(self, request: "Request", index: int) -> None:
        feature = request.mm_features[index]
        current_image_mm_hash = feature.identifier

        if current_image_mm_hash in self._mm_hash_hits:
            self._mm_hashes_need_loads[current_image_mm_hash] = request.get_num_encoder_embeds(index)
            return

        self._miss_count += 1
        self._mm_hashes_need_saves.add(current_image_mm_hash)

    @property
    def hit_rate(self) -> float:
        """Return the cumulative hit rate: L1 hits / total lookups."""
        hits = self._mm_hash_hit_count
        total = hits + self._miss_count
        if total == 0:
            return 0.0
        return hits / total

    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> ECMemcacheConnectorMetadata:
        meta = ECMemcacheConnectorMetadata(
            mm_hashes_need_loads=self._mm_hashes_need_loads,
            mm_hashes_need_saves=self._mm_hashes_need_saves,
        )
        if meta.mm_hashes_need_loads or meta.mm_hashes_need_saves:
            logger.debug(
                "EC meta: %d loads, %d saves this step | "
                "EC meta mm_hashes_need_loads: %r, EC meta mm_hashes_need_saves: %r this step | "
                "full_pixel_hits=%d misses=%d hit_rate=%.2f%%",
                len(meta.mm_hashes_need_loads),
                len(meta.mm_hashes_need_saves),
                meta.mm_hashes_need_loads,
                meta.mm_hashes_need_saves,
                self._mm_hash_hit_count,
                self._miss_count,
                self.hit_rate * 100,
            )
        # ECMemcacheConnectorMetadata will be passed to worker, so states must be cleared before next batch coming
        # and the statistics fields keep remaining
        self._mm_hashes_need_loads = {}
        self._mm_hashes_need_saves = set()
        self._mm_hash_hits.clear()
        return meta

    # ==============================
    # Worker-side methods
    # ==============================

    def start_load_caches(self, encoder_cache: dict[str, torch.Tensor], **kwargs) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECMemcacheConnectorMetadata)
        loads_in_current_step = {
            mm_hash: rows for mm_hash, rows in metadata.mm_hashes_need_loads.items() if mm_hash not in encoder_cache
        }
        if not loads_in_current_step:
            return

        embeddings = self._ec_get_batch(list(loads_in_current_step), list(loads_in_current_step.values()))
        if not embeddings:
            return
        for current_image_mm_hash, embedding in zip(loads_in_current_step, embeddings):
            if embedding is None:
                logger.warning(
                    "EC LOAD miss: current_image_mm_hash=%s (may be evicted by memcache?)",
                    current_image_mm_hash,
                )
                continue
            encoder_cache[current_image_mm_hash] = embedding
            logger.debug(
                "EC LOAD: current_image_mm_hash=%s embedding shape=%r",
                current_image_mm_hash,
                embedding.shape,
            )

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs) -> None:
        if not self._save_rank:
            return
        if mm_hash not in encoder_cache:
            return
        embedding = encoder_cache[mm_hash]
        self._ec_put(mm_hash, embedding)

    # ==============================
    # Worker-side memcache helpers
    # ==============================

    def _wait_recv_buffer_reusable(self) -> None:
        event = self._recv_buffer_reuse_event
        if event is None:
            return
        event.synchronize()
        self._recv_buffer_reuse_event = None

    def _ec_get_batch(self, keys: list[str], num_tokens: list[int]) -> list[torch.Tensor | None] | None:
        """Load values whose row counts come from the scheduler.

        Capacity, offsets and sizes are in bytes: values of different
        modalities can have different widths and share one receive buffer.
        """
        if not keys:
            return None
        embeddings: list[torch.Tensor | None] = [None] * len(keys)
        key_infos = self._backend.batch_get_key_info(keys)
        if not key_infos:
            logger.warning("EC memcache batch_get_key_info failed: keys=%s", keys)
            return None
        if len(key_infos) != len(keys):
            logger.warning(
                "EC memcache batch_get_key_info returned %d results for %d keys",
                len(key_infos),
                len(keys),
            )
            return None

        request_params = self._build_get_request_params(keys, key_infos, num_tokens)
        capacity_bytes = self._recv_buffer_capacity_bytes()
        regular_requests: list[_GetRequestParam] = []
        oversized_requests: list[_GetRequestParam] = []
        for req in request_params:
            if req.size > capacity_bytes:
                oversized_requests.append(req)
            else:
                regular_requests.append(req)

        # First, use the persistent, user-sized buffer for ordinary requests.
        for regular_batch in self._build_capacity_batches(regular_requests, capacity_bytes):
            self._load_regular_requests(regular_batch, embeddings)

        # Second, Oversized requests are deferred. so one temporary registration can be
        # shared by every oversized value in this scheduler batch.
        self._load_oversized_requests(oversized_requests, embeddings)
        return embeddings

    def _recv_buffer_capacity_bytes(self) -> int:
        return self._recv_buffer_tokens * self._hidden_dim * self._elem_size

    def _build_get_request_params(
        self, keys: list[str], key_infos: list[Any], num_tokens: list[int]
    ) -> list[_GetRequestParam]:
        # The value is a contiguous (rows, width) tensor. Rows come from the
        # request, so the width is derived per value rather than assumed from
        # the model config, which differs per modality (vLLM #57904).
        request_params: list[_GetRequestParam] = []
        for i, (key, key_info, rows) in enumerate(zip(keys, key_infos, num_tokens)):
            if key_info is None:
                # Evicted after the scheduler's lookup; the caller logs the miss.
                continue
            nbytes = int(key_info.size())
            if nbytes == 0:
                continue
            bytes_per_column = rows * self._elem_size
            if rows <= 0 or nbytes % bytes_per_column != 0:
                logger.warning(
                    "EC memcache value size does not match the request's encoder "
                    "embedding count: key=%s nbytes=%d rows=%d element_size=%d",
                    key,
                    nbytes,
                    rows,
                    self._elem_size,
                )
                continue
            request_params.append(_GetRequestParam(i, key, nbytes, rows, nbytes // bytes_per_column))
        return request_params

    def _load_regular_requests(
        self,
        request_params: list[_GetRequestParam],
        embeddings: list[torch.Tensor | None],
    ) -> None:
        self._wait_recv_buffer_reusable()
        recv_buffer = self._recv_buffer
        if recv_buffer is None:
            raise RuntimeError("EC receive buffer is unavailable")

        self._load_batch_into_buffer(
            request_params,
            embeddings,
            recv_buffer,
            # The persistent buffer remains registered. Defer the wait until
            # the next reuse so this call does not block on copy-out.
            should_sync_copy_out_event_immediately=False,
        )

    def _load_batch_into_buffer(
        self,
        request_params: list[_GetRequestParam],
        embeddings: list[torch.Tensor | None],
        recv_buffer: torch.Tensor,
        *,
        should_sync_copy_out_event_immediately: bool,
    ) -> None:
        base_addr = recv_buffer.data_ptr()
        flat_buffer = recv_buffer.view(-1)
        offsets: list[int] = []
        offset_bytes = 0
        for req in request_params:
            offsets.append(offset_bytes)
            offset_bytes += req.size

        group_res = self._backend.batch_get_into_buffers(
            [req.key for req in request_params],
            [base_addr + offset for offset in offsets],
            [req.size for req in request_params],
            MmcDirect.COPY_G2L.value,
        )
        logger.debug(
            "EC BATCH GET: keys length=%d keys content=%r direction=%d",
            len(request_params),
            [req.key for req in request_params],
            MmcDirect.COPY_G2L.value,
        )
        if group_res is None:
            for req in request_params:
                logger.warning("EC memcache get failed: key=%s res=None", req.key)
            return
        if len(group_res) != len(request_params):
            logger.warning(
                "EC memcache batch_get_into_buffers returned %d results for %d keys",
                len(group_res),
                len(request_params),
            )

        copy_out_event_enqueued = False
        try:
            for result_idx, (req, offset) in enumerate(zip(request_params, offsets)):
                if result_idx >= len(group_res):
                    logger.warning("EC memcache get returned no result for key=%s", req.key)
                    continue
                code = group_res[result_idx]
                if code != 0:
                    logger.warning("EC memcache get failed: key=%s res=%s", req.key, code)
                    continue
                start = offset // self._elem_size
                staging_view = flat_buffer[start : start + req.num_tokens * req.width].view(req.num_tokens, req.width)
                output = torch.empty(
                    req.num_tokens,
                    req.width,
                    dtype=self._dtype,
                    device="npu",
                )
                output.copy_(staging_view, non_blocking=True)
                copy_out_event_enqueued = True
                embeddings[req.src_idx] = output
                logger.debug(
                    "EC memcache get success: key=%s output shape=%r",
                    req.key,
                    output.shape,
                )
        finally:
            if copy_out_event_enqueued:
                # This event tracks output.copy_(staging_view), which must
                # finish before the staging buffer is overwritten or released.
                copy_done_event = torch.npu.Event()
                copy_done_event.record(torch.npu.current_stream())
                # The param should_sync_copy_out_event_immediately is working with self._wait_recv_buffer_reusable()
                # method.
                # 1. For regular request, should_sync_copy_out_event_immediately is false, we use a global buffer
                # to receive embeddings, and the copy out event can wait util the next batch begins.
                # 2. For oversized request, should_sync_copy_out_event_immediately is true, we use a temporary local
                # buffer to receive embeddings every batch, so the copy out event should be synchronized within
                # the same batch.
                if should_sync_copy_out_event_immediately:
                    copy_done_event.synchronize()
                else:
                    self._recv_buffer_reuse_event = copy_done_event

    @staticmethod
    def _build_capacity_batches(
        request_params: list[_GetRequestParam], capacity_bytes: int
    ) -> list[list[_GetRequestParam]]:
        """Greedily group requests without changing their relative order."""
        batches: list[list[_GetRequestParam]] = []
        current_batch: list[_GetRequestParam] = []
        current_batch_bytes = 0
        for req in request_params:
            if req.size > capacity_bytes:
                raise ValueError(
                    "Request exceeds receive buffer capacity: "
                    f"key={req.key} request_bytes={req.size} "
                    f"capacity_bytes={capacity_bytes}"
                )
            if current_batch_bytes + req.size > capacity_bytes:
                batches.append(current_batch)
                current_batch = []
                current_batch_bytes = 0
            current_batch.append(req)
            current_batch_bytes += req.size
        if current_batch:
            batches.append(current_batch)
        return batches

    def _load_oversized_requests(
        self,
        request_params: list[_GetRequestParam],
        embeddings: list[torch.Tensor | None],
    ) -> None:
        if not request_params:
            return
        self._wait_recv_buffer_reusable()
        temporary_buffer_bytes = max(req.size for req in request_params)
        logger.warning(
            "EC memcache values exceed the configured persistent receive "
            "buffer; using one temporary buffer for this batch: "
            "num_requests=%d temporary_buffer_bytes=%d "
            "persistent_capacity_bytes=%d",
            len(request_params),
            temporary_buffer_bytes,
            self._recv_buffer_capacity_bytes(),
        )
        temporary_buffer = torch.empty(
            temporary_buffer_bytes // self._elem_size,
            dtype=self._dtype,
            device="npu",
        )
        temporary_buffer_ptr = temporary_buffer.data_ptr()
        registered = False
        try:
            # recv_buffer_tokens limits persistent NPU memory only. Oversized
            # values share this per-call staging buffer, which is registered
            # once and released after all second-pass batches finish.
            self._backend.register_buffer(
                [BufferDescriptor(address=temporary_buffer_ptr, size_bytes=temporary_buffer.nbytes)]
            )
            registered = True
            for batch in self._build_capacity_batches(request_params, temporary_buffer_bytes):
                self._load_batch_into_buffer(
                    batch,
                    embeddings,
                    temporary_buffer,
                    # The next second-pass batch overwrites this temporary
                    # buffer, and the buffer is unregistered after the loop.
                    # Therefore each copy-out must complete before returning.
                    should_sync_copy_out_event_immediately=True,
                )
        finally:
            if registered:
                self._backend.unregister_buffer([temporary_buffer_ptr], [temporary_buffer.nbytes])

    def _ec_put(self, mm_hash: str, embedding: torch.Tensor) -> None:
        executor = self._put_executor
        if executor is None:
            raise RuntimeError("EC PUT executor is unavailable on this rank")

        t = embedding.contiguous()
        ready_event = torch.npu.Event()
        ready_event.record(torch.npu.current_stream())
        executor.submit(
            self._put_async,
            mm_hash,
            t,
            ready_event,
        )

    def _put_async(
        self,
        mm_hash: str,
        t: torch.Tensor,
        ready_event,
    ) -> None:
        try:
            torch.npu.set_device(t.device)
            ready_event.synchronize()

            res = self._backend.put_from(
                mm_hash,
                t.data_ptr(),
                t.nbytes,
            )
            if res is None:
                # put_from already logged the underlying failure; don't report a bogus code.
                return
            if res != 0:
                logger.error(
                    "EC PUT backend returned error code %s for mm_hash=%s",
                    res,
                    mm_hash,
                )
                return
        except Exception:
            logger.exception("EC PUT failed: mm_hash=%s", mm_hash)

    def shutdown(self) -> None:
        executor = getattr(self, "_put_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)

        self._wait_recv_buffer_reusable()
        recv_buffer = getattr(self, "_recv_buffer", None)
        if recv_buffer is None:
            return
        if self._recv_buffer_registered:
            self._backend.unregister_buffer([recv_buffer.data_ptr()], [recv_buffer.nbytes])
            self._recv_buffer_registered = False
        self._recv_buffer = None
