# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared utilities for Mooncake KV transfer connectors."""

import asyncio
import contextlib
import hashlib
import queue
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

import httpx
import numpy as np
import numpy.typing as npt
import torch
import zmq
from vllm import envs
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_socket

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    tensor_storage_key,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpec


KV_CACHE_BUFFER_ALIGNMENT = 2 * 1024 * 1024
# Count remote DP engine identities, not their individual ranks or layers.
REMOTE_ENGINE_CACHE_MAX_SIZE = 16000
DEFAULT_ZMQ_TIMEOUT_MS = 1000
MIN_ZMQ_TIMEOUT_MS = 100
# libzmq passes SNDTIMEO/RCVTIMEO as a C 32-bit signed int.
MAX_ZMQ_TIMEOUT_MS = 2**31 - 1


def validate_zmq_timeout_ms(timeout_ms: Any) -> int:
    """Validate a Mooncake ZMQ socket timeout in milliseconds."""
    if type(timeout_ms) is not int or timeout_ms < MIN_ZMQ_TIMEOUT_MS or timeout_ms > MAX_ZMQ_TIMEOUT_MS:
        raise ValueError(
            f"Mooncake zmq_timeout_ms must be an integer in [{MIN_ZMQ_TIMEOUT_MS}, {MAX_ZMQ_TIMEOUT_MS}] ms, "
            f"got {timeout_ms!r}"
        )
    return timeout_ms


def get_zmq_timeout_ms(kv_transfer_config: Any) -> int:
    """Read and validate zmq_timeout_ms from kv_connector_extra_config."""
    timeout_ms = kv_transfer_config.get_from_extra_config("zmq_timeout_ms", DEFAULT_ZMQ_TIMEOUT_MS)
    return validate_zmq_timeout_ms(timeout_ms)


def align_swa_blocks(
    local_blocks: list[int] | tuple[int, ...],
    remote_blocks: list[int] | tuple[int, ...],
    local_origin: int,
    remote_origin: int,
    local_page_size: int,
    remote_page_size: int,
    local_scale: int,
    remote_scale: int,
    start_token: int,
    end_token: int,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
    """Map the shared sliding-window interval to physical blocks on both workers."""
    block_size, remainder = divmod(local_page_size, local_scale)
    if remainder or remote_page_size != remote_scale * block_size:
        raise ValueError("Mooncake SWA requires the same P/D kernel block size")
    first = max(local_origin * local_scale, remote_origin * remote_scale, start_token // block_size)
    stop = min(
        (local_origin + len(local_blocks)) * local_scale,
        (remote_origin + len(remote_blocks)) * remote_scale,
        cdiv(end_token, block_size),
    )
    count = max(0, stop - first) if start_token < end_token else 0

    def expand(blocks, origin, scale):
        page, offset = divmod(first, scale)
        begin = page - origin
        pages = np.asarray(blocks[begin : begin + cdiv(offset + count, scale)], dtype=np.uint64)
        return (pages[:, None] * scale + np.arange(scale, dtype=np.uint64)).ravel()[offset : offset + count]

    local = expand(local_blocks, local_origin, local_scale)
    remote = expand(remote_blocks, remote_origin, remote_scale)
    # All offsets of logical page zero are padding.
    resident = (local >= local_scale) & (remote >= remote_scale)
    return local[resident], remote[resident]


def truncate_request_for_prefill(request, *, hash_block_size: int | None = None, lookahead: int = 0) -> None:
    """Leave the last prompt token to D, before P performs prefix lookup.

    Shared by direct-transfer and pool-backed PD. Callers decide whether the
    cache contract requires truncation and retain any original prompt identity.
    """
    params = request.kv_transfer_params
    if params is None or params.get("_p_side_truncated") or request.num_prompt_tokens <= 1:
        return
    if request.prompt_token_ids is not None:
        request.prompt_token_ids.pop()
    elif request.prompt_embeds is not None:
        request.prompt_embeds = request.prompt_embeds[:-1]
    else:
        return
    request._all_token_ids.pop()
    request.num_prompt_tokens -= 1
    request.max_tokens = 1
    if hash_block_size is None:
        request.block_hashes.clear()
        request.update_block_hashes()
    elif callable(truncate_hashes := getattr(request, "truncate_block_hashes", None)):
        truncate_hashes(hash_block_size, lookahead)
    else:
        from vllm_ascend.distributed.kv_transfer.utils.utils import truncate_block_hashes_fallback

        truncate_block_hashes_fallback(request, hash_block_size, lookahead)
    params["_p_side_truncated"] = True


def get_global_kv_cache_groups(kv_cache_config: "KVCacheConfig") -> Sequence["KVCacheGroup"]:
    """Return unprojected KV cache groups across the supported vLLM lanes."""
    global_groups = getattr(kv_cache_config, "global_kv_cache_groups", ())
    if isinstance(global_groups, (tuple, list)) and global_groups:
        return global_groups
    return kv_cache_config.kv_cache_groups


def get_group_distinct_specs(group: "KVCacheGroup") -> tuple["KVCacheSpec", ...]:
    """Return the deduplicated physical specs of a KV cache group."""
    return tuple(dict.fromkeys(group.kv_cache_specs.values()))


def get_spec_dcp_size(spec: "KVCacheSpec", ordinary_dcp_size: int, *, is_circular: bool) -> int:
    """Resolve per-layer sequence sharding without changing the scheduler spec.

    Ordinary DCP and Indexer CP are mutually exclusive today; the latter's
    TP width applies only to the sharded Index K layers, not the connector.
    """
    if is_circular:
        return 1
    if isinstance(spec, AscendSFAIndexerCacheSpec):
        # Replicated indexer pages already contain all sequence pieces.
        if spec.sfa_dcp_replicated_indexer_size > 1:
            return 1
        if spec.indexer_cp_size > 1:
            return spec.indexer_cp_size
    return ordinary_dcp_size if spec.dcp_sharded else 1


def get_spec_dcp_rank(spec: "KVCacheSpec", ordinary_dcp_rank: int, tp_rank: int) -> int:
    """Indexer CP owns historical pages by TP rank; other layers use DCP."""
    if isinstance(spec, AscendSFAIndexerCacheSpec) and spec.indexer_cp_size > 1:
        return tp_rank
    return ordinary_dcp_rank


class MooncakeMetaserverClient:
    """Submit D metadata in the background and surface failures to the scheduler."""

    def __init__(self) -> None:
        # The metaserver responds after P finishes, not when it accepts D's
        # metadata. Allow the request lifetime for that response.
        self.client = httpx.AsyncClient(
            # A batch may wait for every child's metadata before dispatching P.
            # Limit idle connections only, so waiting responses cannot block it.
            limits=httpx.Limits(max_connections=None),
            timeout=httpx.Timeout(
                envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                connect=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
            ),
        )
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._loop = asyncio.new_event_loop()
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        self._thread = threading.Thread(target=self._loop.run_forever, name="MooncakeMetaserver", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:
            self._loop.close()
            raise

    def submit(self, request_id: str, url: str | None, message: dict[str, Any]) -> None:
        try:
            if not isinstance(url, str):
                raise ValueError("Metaserver URL is missing or is not a string")
            parsed_url = httpx.URL(url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.host:
                raise ValueError("Metaserver requires an absolute HTTP(S) URL")
        except (TypeError, ValueError, httpx.InvalidURL) as error:
            self._results.put((request_id, error, True))
            return

        # submit() and shutdown() are owned by the scheduler thread; HTTP tasks
        # and their completion callbacks are owned by the background loop.
        try:
            if self._closed:
                raise RuntimeError("Mooncake metaserver client is closed")
            self._loop.call_soon_threadsafe(self._start_request, request_id, url, message)
        except RuntimeError as error:
            self._results.put((request_id, error, True))

    def _start_request(self, request_id: str, url: str, message: dict[str, Any]) -> None:
        task = self._loop.create_task(self._access_metaserver(url, message))
        self._tasks.add(task)
        task.add_done_callback(lambda result: self._on_done(request_id, result))

    async def _access_metaserver(self, url: str, message: dict[str, Any]) -> None:
        # Only connection establishment is retried: a lost response may follow
        # a successful P dispatch, so do not replay the request after a timeout.
        for attempt in range(3):
            try:
                response = await self.client.post(url, json=message)
                response.raise_for_status()
                return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == 2:
                    raise

    def _on_done(self, request_id: str, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            not_dispatched = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
            self._results.put((request_id, error, not_dispatched))

    def record_dispatch_failure(self, request_id: str, error: BaseException, *, not_dispatched: bool) -> None:
        """Only mark a request undispatched if P cannot have received its block addresses."""
        self._results.put((request_id, error, not_dispatched))

    def get_failed_requests(self) -> dict[str, bool]:
        """Return failed D requests and whether P dispatch can be ruled out."""
        failed_requests: dict[str, bool] = {}
        while True:
            try:
                request_id, error, not_dispatched = self._results.get_nowait()
            except queue.Empty:
                return failed_requests
            logger.error("Mooncake metaserver dispatch failed for %s: %s", request_id, error)
            # Preserve uncertainty if more than one failure was recorded.
            failed_requests[request_id] = failed_requests.get(request_id, True) and not_dispatched

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop).result()
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()

    async def _shutdown(self) -> None:
        try:
            # Drain accepted metadata before closing HTTP: cancellation cannot
            # establish whether P has already started writing D's blocks.
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
        finally:
            await self.client.aclose()


@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Iterator[Any]:
    """Create a Mooncake ROUTER or REQ socket and clean up its context."""
    if socket_type not in (zmq.ROUTER, zmq.REQ):  # type: ignore[attr-defined]
        raise ValueError(f"Unexpected socket type: {socket_type}")

    context: Any | None = None
    try:
        context = zmq.Context()  # type: ignore[attr-defined]
        yield make_zmq_socket(
            ctx=context,
            path=addr,
            socket_type=socket_type,
            bind=socket_type == zmq.ROUTER,  # type: ignore[attr-defined]
        )
    finally:
        if context is not None:
            context.destroy(linger=0)


def as_kv_cache_tensors(cache_or_caches: Any) -> tuple[torch.Tensor, ...]:
    """Normalize one layer's KV cache into a tuple of tensors."""
    if isinstance(cache_or_caches, torch.Tensor):
        return (cache_or_caches,)
    if isinstance(cache_or_caches, (list, tuple)) and all(isinstance(cache, torch.Tensor) for cache in cache_or_caches):
        return tuple(cache_or_caches)
    raise TypeError(
        f"A layer KV cache must be a tensor or a list/tuple of tensors, but got {type(cache_or_caches).__name__}."
    )


def _get_storage_nbytes(tensor: torch.Tensor) -> int:
    """Return the byte size of the allocation backing tensor."""
    try:
        return tensor.untyped_storage().nbytes()
    except Exception:
        try:
            return tensor.storage().nbytes()
        except Exception:
            return tensor.nbytes


def _get_tensor_span_nbytes(tensor: torch.Tensor) -> int:
    """Return the physical byte span touched by a strided tensor view."""
    if tensor.numel() == 0:
        return 0
    return tensor.element_size() + sum(
        (size - 1) * stride * tensor.element_size() for size, stride in zip(tensor.shape, tensor.stride())
    )


def collect_configured_register_regions(
    kv_cache_config: "KVCacheConfig",
    kv_caches: dict[str, Any],
) -> RegisterRegions:
    """Collect one registration range per configured backing storage."""
    ranges_by_storage: dict[int, tuple[int, int]] = {}
    configured_tensor_count = 0

    def merge_storage_range(
        storage_key: int,
        register_start: int,
        register_end: int,
    ) -> None:
        previous_range = ranges_by_storage.get(storage_key)
        if previous_range is None:
            ranges_by_storage[storage_key] = (register_start, register_end)
        else:
            ranges_by_storage[storage_key] = (
                min(previous_range[0], register_start),
                max(previous_range[1], register_end),
            )

    for tensor_config in kv_cache_config.kv_cache_tensors:
        layer_names = get_kv_cache_tensor_layers(tensor_config)
        if not layer_names:
            continue

        cache_tensors: list[torch.Tensor] = []
        for layer_name in layer_names:
            cache_tensors.extend(cache for cache in as_kv_cache_tensors(kv_caches.get(layer_name)) if cache.numel() > 0)

        caches_by_storage: dict[int, list[torch.Tensor]] = {}
        for cache in cache_tensors:
            storage_key = tensor_storage_key(cache)
            caches_by_storage.setdefault(storage_key, []).append(cache)

        if len(caches_by_storage) == 1:
            # The model runner over-allocates by one alignment unit and returns
            # views into the aligned suffix of that raw storage. ``offset`` is
            # relative to the standardized backing, not necessarily to the
            # first logical view (for example, compressor scale follows K in a
            # padded page), so recover the backing from the storage boundary.
            storage_key, storage_caches = next(iter(caches_by_storage.items()))
            storage_end = storage_key + _get_storage_nbytes(storage_caches[0])
            aligned_start = (
                (storage_key + KV_CACHE_BUFFER_ALIGNMENT - 1) // KV_CACHE_BUFFER_ALIGNMENT * KV_CACHE_BUFFER_ALIGNMENT
            )
            configured_end = aligned_start + tensor_config.size
            views_fit_configured_range = all(
                aligned_start <= cache.data_ptr()
                and cache.data_ptr() + _get_tensor_span_nbytes(cache) <= configured_end
                for cache in storage_caches
            )
            if configured_end <= storage_end and views_fit_configured_range:
                merge_storage_range(
                    storage_key,
                    aligned_start,
                    configured_end,
                )
            else:
                # Cache types that allocate components independently do not
                # expose the standardized shared backing. Register the actual
                # allocation range instead.
                register_start = min(cache.data_ptr() for cache in storage_caches)
                if storage_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={storage_end}.")
                merge_storage_range(storage_key, register_start, storage_end)
        else:
            # Some cache types initialize component tensors independently.
            # The config size cannot be applied to every storage, so register
            # the actual range of each allocation.
            for storage_key, storage_caches in caches_by_storage.items():
                register_start = min(cache.data_ptr() for cache in storage_caches)
                register_end = max(storage_key + _get_storage_nbytes(cache) for cache in storage_caches)
                if register_end <= register_start:
                    raise ValueError(f"Invalid KV cache storage range: start={register_start}, end={register_end}.")
                merge_storage_range(storage_key, register_start, register_end)

        configured_tensor_count += 1

    if not ranges_by_storage:
        raise ValueError("KV cache config contains no registerable tensors.")

    ptrs = [region[0] for region in ranges_by_storage.values()]
    lengths = [region[1] - region[0] for region in ranges_by_storage.values()]
    return RegisterRegions(
        ptrs=ptrs,
        lengths=lengths,
        logical_tensor_count=configured_tensor_count,
        logical_total_bytes=sum(lengths),
    )


_KT = TypeVar("_KT")
_VT = TypeVar("_VT")


@dataclass
class SizedDict(OrderedDict[_KT, _VT]):
    """Insertion-ordered mapping with a bounded number of entries."""

    def __init__(self, max_size: int = 16000, *args: Any, **kwargs: Any) -> None:
        self.max_size = max_size
        super().__init__(*args, **kwargs)

    def __setitem__(self, key: _KT, value: _VT) -> None:
        super().__setitem__(key, value)
        if len(self) > self.max_size:
            self.popitem(last=False)

    def __getitem__(self, key: _KT) -> _VT:
        try:
            return super().__getitem__(key)
        except KeyError:
            value = cast(_VT, {})
            self[key] = value
            return value


def worker_rank_to_dcp_rank(worker_rank: int, pcp_size: int, dcp_size: int) -> int:
    """Return a Mooncake worker's rank within its vLLM DCP group."""
    # vLLM sorts each DCP group by ascending global rank (https://github.com/vllm-project/vllm/pull/64534).
    #     group_ranks = [sorted(x.tolist()) for x in group_ranks]
    # PCP varies fastest in Mooncake worker IDs and TP varies fastest in global rank order.
    worker_rank_in_group = worker_rank % dcp_size
    tp_rank_in_group, pcp_rank_in_group = divmod(worker_rank_in_group, pcp_size)
    tp_size_in_group = dcp_size // pcp_size
    return pcp_rank_in_group * tp_size_in_group + tp_rank_in_group


def group_concurrent_contiguous(
    src: list[int],
    dst: list[int],
    src_block_stride: int = 1,
    dst_block_stride: int = 1,
    block_len: int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """Group block ids that are contiguous in both id space and memory."""
    src_indices: npt.NDArray[np.int64] = np.array(src, dtype=np.int64)
    dst_indices: npt.NDArray[np.int64] = np.array(dst, dtype=np.int64)

    if src_indices.size == 0:
        return [], []

    src_byte_contiguous = np.diff(src_indices) * src_block_stride == block_len
    dst_byte_contiguous = np.diff(dst_indices) * dst_block_stride == block_len
    brk = np.where(~(src_byte_contiguous & dst_byte_contiguous))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def coalesce_adjacent_page_components(
    components: Sequence[tuple[int, int, int, int, int]],
) -> list[tuple[int, int, int, int, int]]:
    """Merge byte-adjacent same-page components into one transfer span.

    Each tuple is ``(local_addr, remote_addr, local_stride, remote_stride,
    transfer_len)`` for a whole-block component transfer. Adjacent components
    whose per-peer block strides match across components and have zero gap
    between them on both peers are combined into one contiguous span without
    crossing either peer's page stride.
    """
    merged: list[tuple[int, int, int, int, int]] = []
    for local_addr, remote_addr, local_stride, remote_stride, transfer_len in components:
        if transfer_len <= 0:
            merged.append((local_addr, remote_addr, local_stride, remote_stride, transfer_len))
            continue
        if merged:
            prev_local, prev_remote, prev_lstride, prev_rstride, prev_len = merged[-1]
            combined_len = prev_len + transfer_len
            if (
                prev_len > 0
                and prev_lstride == local_stride
                and prev_rstride == remote_stride
                and local_addr == prev_local + prev_len
                and remote_addr == prev_remote + prev_len
                and combined_len <= local_stride
                and combined_len <= remote_stride
            ):
                merged[-1] = (prev_local, prev_remote, prev_lstride, prev_rstride, combined_len)
                continue
        merged.append((local_addr, remote_addr, local_stride, remote_stride, transfer_len))
    return merged


def split_if_not_byte_contiguous(
    src_groups: list[list[int]],
    dst_groups: list[list[int]],
    src_block_stride: int,
    dst_block_stride: int,
    block_len: int,
) -> tuple[list[list[int]], list[list[int]]]:
    if src_block_stride == block_len and dst_block_stride == block_len:
        return src_groups, dst_groups

    src = [bid for group in src_groups for bid in group]
    dst = [bid for group in dst_groups for bid in group]
    return group_concurrent_contiguous(
        src,
        dst,
        src_block_stride=src_block_stride,
        dst_block_stride=dst_block_stride,
        block_len=block_len,
    )


def string_to_int64_hash(input_str):
    """
    Hash the string using SHA-256 and convert it into an int64 integer.
    """
    hashed_bytes = hashlib.sha256(input_str.encode("utf-8")).digest()
    trunked_bytes = hashed_bytes[:8]
    uint64_value = struct.unpack("<Q", trunked_bytes)[0]
    return uint64_value


def ensure_zmq_send(
    socket: zmq.Socket,  # type: ignore
    data: bytes,
    path: str,
    max_retries: int = 3,
):
    retries_left = max_retries
    while True:
        try:
            socket.send(data)
            return
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Send failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Send failed after all retries. error=%s. ", e)
                raise RuntimeError(f"Failed to send data to {path} after {max_retries} retries: {e}")


def ensure_zmq_recv(
    socket: zmq.Socket,  # type: ignore
    path: str,
    max_retries: int = 3,
) -> bytes:
    retries_left = max_retries
    while True:
        try:
            return socket.recv()
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Receive failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Receive failed after all retries. source=%s, error=%s. ", path, e)
                raise RuntimeError(f"Failed to receive data after {max_retries} retries: {e}")


__all__ = [
    "DEFAULT_ZMQ_TIMEOUT_MS",
    "MAX_ZMQ_TIMEOUT_MS",
    "MIN_ZMQ_TIMEOUT_MS",
    "REMOTE_ENGINE_CACHE_MAX_SIZE",
    "SizedDict",
    "as_kv_cache_tensors",
    "coalesce_adjacent_page_components",
    "collect_configured_register_regions",
    "ensure_zmq_recv",
    "ensure_zmq_send",
    "get_global_kv_cache_groups",
    "get_group_distinct_specs",
    "get_zmq_timeout_ms",
    "group_concurrent_contiguous",
    "split_if_not_byte_contiguous",
    "string_to_int64_hash",
    "validate_zmq_timeout_ms",
    "worker_rank_to_dcp_rank",
    "zmq_ctx",
]
