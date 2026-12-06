# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared utilities for Mooncake KV transfer connectors."""

import contextlib
import hashlib
import queue
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

import httpx
import numpy as np
import numpy.typing as npt
import torch
import zmq
from vllm import envs
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_socket

from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    tensor_storage_key,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


KV_CACHE_BUFFER_ALIGNMENT = 2 * 1024 * 1024


class MooncakeMetaserverClient:
    """Submit D metadata in the background and surface failures to the scheduler."""

    def __init__(self) -> None:
        # The metaserver responds after P finishes, not when it accepts D's
        # metadata. Allow the request lifetime for that response.
        self.client = httpx.Client(
            timeout=httpx.Timeout(
                envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                connect=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
            )
        )
        # Each D DP engine has its own pool: at most 32 metaserver POSTs can
        # run concurrently, and each occupies a thread until P finishes.
        # TODO: decouple metadata acceptance from P completion. A multi-prompt
        # batch can exhaust this pool while the proxy waits for its remaining
        # queued metadata, causing all involved POSTs to wait until timeout.
        self.executor = ThreadPoolExecutor(max_workers=32, thread_name_prefix="MooncakeMetaserver")
        self._results: queue.SimpleQueue = queue.SimpleQueue()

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

        # submit() can enqueue work before starting a thread raises. Gate the
        # HTTP call so a rejected submission can never publish D block addresses.
        submitted = threading.Event()
        accepted = False

        def send() -> None:
            submitted.wait()
            if accepted:
                self._access_metaserver(url, message)

        try:
            future = self.executor.submit(send)
        except RuntimeError as error:
            self._results.put((request_id, error, True))
        else:
            accepted = True
            future.add_done_callback(lambda result: self._on_done(request_id, result))
        finally:
            submitted.set()

    def _access_metaserver(self, url: str, message: dict[str, Any]) -> None:
        # Only connection establishment is retried: a lost response may follow
        # a successful P dispatch, so do not replay the request after a timeout.
        for attempt in range(3):
            try:
                response = self.client.post(url, json=message)
                response.raise_for_status()
                return
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt == 2:
                    raise

    def _on_done(self, request_id: str, future: Future) -> None:
        if not future.cancelled() and (error := future.exception()) is not None:
            not_dispatched = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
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
        try:
            self.executor.shutdown(wait=True, cancel_futures=True)
        finally:
            self.client.close()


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


def resolve_transfer_kernel_block_split(
    *,
    local_layer_block_size: int,
    local_block_size_scale: int,
    remote_layer_block_size: int,
    remote_block_size_scale: int,
    local_block_strides: Sequence[int],
    local_block_lens: Sequence[int],
    local_block_shapes: Sequence[tuple[int, ...]],
    remote_block_strides: Sequence[int],
    remote_block_lens: Sequence[int],
    remote_block_shapes: Sequence[tuple[int, ...]],
    allow_split: bool,
) -> tuple[int, int, int] | None:
    """Resolve a common kernel block size and per-side sub-block split factors.

    When P and D use different kernel block sizes for a contiguous, token-major
    whole-block cache (for example, Qwen3.8 QSA compressed keys with 512-token
    pages on one side and 128-token pages on the other under asymmetric TP),
    virtually split the larger kernel block into integer sub-blocks matching
    the smaller kernel block size.
    """
    local_kernel_block_size = local_layer_block_size // local_block_size_scale
    remote_kernel_block_size = remote_layer_block_size // remote_block_size_scale
    if local_kernel_block_size == remote_kernel_block_size:
        return local_kernel_block_size, 1, 1
    if not allow_split or local_kernel_block_size <= 0 or remote_kernel_block_size <= 0:
        return None
    if local_kernel_block_size > remote_kernel_block_size:
        if local_kernel_block_size % remote_kernel_block_size != 0:
            return None
        local_split = local_kernel_block_size // remote_kernel_block_size
        remote_split = 1
        effective_kernel_block_size = remote_kernel_block_size
    else:
        if remote_kernel_block_size % local_kernel_block_size != 0:
            return None
        local_split = 1
        remote_split = remote_kernel_block_size // local_kernel_block_size
        effective_kernel_block_size = local_kernel_block_size

    if not local_block_lens or len(local_block_lens) != len(remote_block_lens):
        return None
    if (
        len(local_block_strides) != len(local_block_lens)
        or len(remote_block_strides) != len(remote_block_lens)
        or len(local_block_shapes) != len(local_block_lens)
        or len(remote_block_shapes) != len(remote_block_lens)
    ):
        return None

    for local_stride, local_len, local_shape, remote_stride, remote_len, remote_shape in zip(
        local_block_strides,
        local_block_lens,
        local_block_shapes,
        remote_block_strides,
        remote_block_lens,
        remote_block_shapes,
        strict=True,
    ):
        if local_split > 1 and (local_stride != local_len or local_len % local_split != 0):
            return None
        if remote_split > 1 and (remote_stride != remote_len or remote_len % remote_split != 0):
            return None
        if local_len // local_split != remote_len // remote_split:
            return None
        # Only multi-dimensional token-major blocks (dim 0 = tokens/keys per
        # page) can be linearly subdivided. 1D flat component-major MLA pages
        # interleave components across the page and must not be split.
        if (
            len(local_shape) < 2
            or len(local_shape) != len(remote_shape)
            or local_shape[1:] != remote_shape[1:]
            or local_shape[0] * remote_split != remote_shape[0] * local_split
        ):
            return None

    return effective_kernel_block_size, local_split, remote_split


__all__ = [
    "SizedDict",
    "as_kv_cache_tensors",
    "collect_configured_register_regions",
    "ensure_zmq_recv",
    "ensure_zmq_send",
    "group_concurrent_contiguous",
    "resolve_transfer_kernel_block_split",
    "split_if_not_byte_contiguous",
    "string_to_int64_hash",
    "worker_rank_to_dcp_rank",
    "zmq_ctx",
]
