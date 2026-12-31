# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Bounded conversion of the physical block pairs already selected by V2."""

import threading
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from . import KVTransform, Plane

# The registered address must be IPC exportable on HIXL.
_ALIGNMENT = 2 * 1024 * 1024
_CHUNK_TOKENS = 4096
_BUFFERS = 2
Transfer = Callable[[np.ndarray, np.ndarray, np.ndarray], int]


@dataclass(frozen=True)
class _Layer:
    caches: tuple[torch.Tensor, ...]
    local: tuple[Plane, ...]
    remote: tuple[Plane, ...]
    page_tokens: int


class TransformExecutor:
    """Two aligned staging buffers per active worker; transport stays synchronous.

    Push gathers P pages and writes converted staging rows. Pull reads P rows
    into staging and scatters converted pages into D. Chunk N+1 is converted
    while chunk N is written or read; a buffer is reused only after the
    previous synchronous transfer (and its device work) completed.
    """

    def __init__(self, transform: KVTransform, producer: bool):
        self.transform = transform
        self.producer = producer
        self.layers: dict[str, _Layer] = {}
        self.lock = threading.Lock()
        self.stream: Any = None
        self.buffers: list[torch.Tensor] = []

    def bind(self, name: str, spec: Any, caches: tuple[torch.Tensor, ...], num_blocks: int) -> bool:
        """Bind a convertible layer. Passthrough returns False; a mismatch on a
        configured transform raises so a bad layout never silently copies raw bytes."""
        layouts = self.transform.layouts(spec, self.producer)
        if layouts is None:
            return False
        src, dst = layouts
        local, remote = (src, dst) if self.producer else (dst, src)
        if len(dst) != 1:
            raise ValueError(f"kv_transform {self.transform.mode}: target must be one plane, layer {name}")
        if len(caches) != len(local) or not caches or caches[0].ndim != 4:
            raise ValueError(f"kv_transform {self.transform.mode}: layer {name} cache count/rank mismatch")
        pages, tokens = caches[0].shape[:2]
        if (
            num_blocks <= 0
            or pages <= 0
            or not 0 < tokens <= _CHUNK_TOKENS
            or pages % num_blocks
            or pages * tokens != num_blocks * spec.block_size
        ):
            raise ValueError(f"kv_transform {self.transform.mode}: layer {name} page geometry mismatch")
        for cache, plane in zip(caches, local):
            if (
                cache.shape != (pages, tokens, 1, plane.width)
                or cache.dtype != plane.dtype
                or not cache[0].is_contiguous()
                or cache.stride(0) < tokens * plane.width
                or cache.device != caches[0].device
            ):
                raise ValueError(
                    f"kv_transform {self.transform.mode}: layer {name} does not match "
                    f"Plane({plane.width}, {plane.dtype})"
                )
        self.layers[name] = _Layer(caches, local, remote, tokens)
        return True

    def allocate(self) -> list[torch.Tensor]:
        if not self.layers:
            raise ValueError("kv_transform: no convertible layer is bound")
        device = next(iter(self.layers.values())).caches[0].device
        if device.type != "cpu":
            self.stream = torch.npu.Stream(device=device)
        size = _CHUNK_TOKENS * max(sum(p.nbytes for p in layer.remote) for layer in self.layers.values())
        self.buffers = []
        for _ in range(_BUFFERS):
            storage = torch.empty(size + _ALIGNMENT, dtype=torch.uint8, device=device)
            offset = -storage.data_ptr() % _ALIGNMENT
            self.buffers.append(storage[offset : offset + size])
        self._warmup(device)
        return self.buffers

    def _warmup(self, device) -> None:
        if device.type != "npu" or not self.layers:
            return
        if self.stream is not None:
            self.stream.synchronize()
        layer = next(iter(self.layers.values()))
        planes = layer.local if self.producer else layer.remote
        parts = [torch.ones(layer.page_tokens, p.width, dtype=p.dtype, device=device) for p in planes]
        with torch.inference_mode():
            self.transform.convert(*parts)
        if self.stream is not None:
            self.stream.synchronize()

    def transfer(
        self,
        name: str,
        local_ids: Sequence[int] | np.ndarray,
        remote_ids: Sequence[int] | np.ndarray,
        peer: Any,
        index: int,
        bases: list[int],
        submit: Transfer,
    ) -> int:
        """Return the transport status, or a negative status for an unsafe page mapping."""
        layer = self.layers[name]
        tokens = layer.page_tokens
        sizes = [tokens * p.nbytes for p in layer.remote]
        strides = peer.block_strides[index]
        scales = peer.block_size_scales[index]
        if (
            len(bases) != len(sizes)
            or peer.block_lens[index] != sizes
            or any(base <= 0 for base in bases)
            or len(strides) != len(sizes)
            or any(stride < size for stride, size in zip(strides, sizes))
            or len(scales) != len(sizes)
            or any(scale * tokens != peer.layer_block_sizes[index] for scale in scales)
            or len(local_ids) != len(remote_ids)
        ):
            return -1
        if len(local_ids) == 0:
            return 0
        local = np.asarray(local_ids, dtype=np.int64)
        remote = np.asarray(remote_ids, dtype=np.int64)
        if (
            local.min() < 0
            or local.max() >= layer.caches[0].shape[0]
            or remote.min() < 0
            or remote.max() >= peer.num_blocks * scales[0]
        ):
            return -1
        step = _CHUNK_TOKENS // tokens
        with self.lock:
            return self._pipeline(layer, local, remote, bases, strides, submit, step)

    def _pipeline(self, layer, local, remote, bases, strides, submit, step) -> int:
        pending: tuple[Any, np.ndarray, np.ndarray, np.ndarray] | None = None
        index = 0
        try:
            for start in range(0, len(local), step):
                end = min(start + step, len(local))
                buffer = self.buffers[index % len(self.buffers)]
                views, staging_addrs, peer_addrs, sizes = self._stage(layer, buffer, remote[start:end], bases, strides)
                context = torch.npu.stream(self.stream) if self.stream is not None else nullcontext()
                with torch.inference_mode(), context:
                    tokens = (end - start) * layer.page_tokens
                    ids = torch.tensor(local[start:end], device=buffer.device)
                    if self.producer:
                        parts = [cache.index_select(0, ids).reshape(tokens, -1) for cache in layer.caches]
                        converted = self.transform.convert(*parts)
                        if converted.shape != views[0].shape or converted.dtype != views[0].dtype:
                            return self._abort()
                        views[0].copy_(converted)
                    else:
                        # The transfer API takes (local, remote, lengths) for a read:
                        # read from the peer page into the local staging buffer.
                        read = submit(staging_addrs, peer_addrs, sizes)
                        if read < 0:
                            return read
                        (cache,) = layer.caches
                        converted = self.transform.convert(*views)
                        if converted.shape != (tokens, cache.shape[-1]) or converted.dtype != cache.dtype:
                            return self._abort()
                        cache.index_copy_(0, ids, converted.reshape(end - start, *cache.shape[1:]))
                    event = torch.npu.Event() if self.stream is not None else None
                    if event is not None:
                        event.record()
                if pending is not None:
                    if pending[0] is not None:
                        pending[0].synchronize()
                    ret = submit(pending[1], pending[2], pending[3]) if self.producer else 0
                    if ret < 0:
                        return ret
                pending = (event, staging_addrs, peer_addrs, sizes)
                index += 1
            if pending is not None:
                if pending[0] is not None:
                    pending[0].synchronize()
                if self.producer:
                    ret = submit(pending[1], pending[2], pending[3])
                    if ret < 0:
                        return ret
        finally:
            if self.stream is not None:
                self.stream.synchronize()
        return 0

    def _abort(self) -> int:
        if self.stream is not None:
            self.stream.synchronize()
        return -1

    def _stage(self, layer, buffer, remote, bases, strides):
        if not self.buffers:
            raise RuntimeError("kv_transform staging buffer is not allocated")
        count = len(remote)
        tokens = count * layer.page_tokens
        views: list[torch.Tensor] = []
        staging: list[np.ndarray] = []
        peer: list[np.ndarray] = []
        lengths: list[np.ndarray] = []
        offset = 0
        for plane, base, stride in zip(layer.remote, bases, strides):
            size = layer.page_tokens * plane.nbytes
            view = buffer[offset : offset + count * size].view(plane.dtype).view(tokens, plane.width)
            views.append(view)
            offset += count * size
            staging.append(view.data_ptr() + np.arange(count, dtype=np.uint64) * size)
            peer.append(base + remote.astype(np.uint64) * stride)
            lengths.append(np.full(count, size, dtype=np.uint64))
        return views, np.concatenate(staging), np.concatenate(peer), np.concatenate(lengths)
