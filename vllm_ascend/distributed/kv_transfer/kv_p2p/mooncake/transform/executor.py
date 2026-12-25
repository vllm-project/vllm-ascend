# SPDX-License-Identifier: Apache-2.0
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
Transfer = Callable[[np.ndarray, np.ndarray, np.ndarray], int]


@dataclass(frozen=True)
class _Layer:
    caches: tuple[torch.Tensor, ...]
    remote: tuple[Plane, ...]
    page_tokens: int


class TransformExecutor:
    """One staging allocation per active worker. Transport remains synchronous.

    Push gathers P pages and writes converted staging rows. Pull reads P rows
    into staging and scatters converted pages into D. All executor threads share
    one stream and buffer, so a chunk owns both through I/O and device completion.
    """

    def __init__(self, transform: KVTransform, producer: bool):
        self.transform = transform
        self.producer = producer
        self.layers: dict[str, _Layer] = {}
        self.lock = threading.Lock()
        self.stream: Any = None
        self.buffer: torch.Tensor | None = None

    def bind(self, name: str, spec: Any, caches: tuple[torch.Tensor, ...], num_blocks: int) -> bool:
        layouts = self.transform.layouts(spec, self.producer)
        if layouts is None:
            return False
        src, dst = layouts
        local, remote = (src, dst) if self.producer else (dst, src)
        if len(dst) != 1 or len(caches) != len(local) or not caches or caches[0].ndim != 4:
            return False
        pages, tokens = caches[0].shape[:2]
        if (
            num_blocks <= 0
            or pages <= 0
            or not 0 < tokens <= _CHUNK_TOKENS
            or pages % num_blocks
            or pages * tokens != num_blocks * spec.block_size
        ):
            return False
        for cache, plane in zip(caches, local):
            if (
                cache.shape != (pages, tokens, 1, plane.width)
                or cache.dtype != plane.dtype
                or not cache[0].is_contiguous()
                or cache.stride(0) < tokens * plane.width
                or cache.device != caches[0].device
            ):
                return False
        self.layers[name] = _Layer(caches, remote, tokens)
        return True

    def allocate(self) -> torch.Tensor:
        device = next(iter(self.layers.values())).caches[0].device
        if device.type != "cpu":
            self.stream = torch.npu.Stream(device=device)
        size = _CHUNK_TOKENS * max(sum(p.nbytes for p in layer.remote) for layer in self.layers.values())
        storage = torch.empty(size + _ALIGNMENT, dtype=torch.uint8, device=device)
        offset = -storage.data_ptr() % _ALIGNMENT
        self.buffer = storage[offset : offset + size]
        return self.buffer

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
            or any(scale * tokens != peer.layer_block_sizes[index] for scale in scales)
            or len(scales) != len(sizes)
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
        for start in range(0, len(local), step):
            end = start + step
            context = torch.npu.stream(self.stream) if self.stream is not None else nullcontext()
            with self.lock, torch.inference_mode(), context:
                ret = self._chunk(layer, local[start:end], remote[start:end], bases, strides, submit)
                if ret < 0:
                    return ret
        return 0

    def _chunk(self, layer, local, remote, bases, strides, submit):
        if self.buffer is None:
            return -1
        count = len(local)
        tokens = count * layer.page_tokens
        views = []
        staging, peer, lengths = [], [], []
        offset = 0
        for plane, base, stride in zip(layer.remote, bases, strides):
            size = layer.page_tokens * plane.nbytes
            view = self.buffer[offset : offset + count * size].view(plane.dtype).view(tokens, plane.width)
            views.append(view)
            offset += count * size
            staging.append(view.data_ptr() + np.arange(count, dtype=np.uint64) * size)
            peer.append(base + remote.astype(np.uint64) * stride)
            lengths.append(np.full(count, size, dtype=np.uint64))

        staging_addrs = np.concatenate(staging)
        peer_addrs = np.concatenate(peer)
        sizes = np.concatenate(lengths)
        if not self.producer:
            ret = submit(peer_addrs, staging_addrs, sizes)
            if ret < 0:
                return ret

        try:
            ids = torch.tensor(local, device=self.buffer.device)
            if self.producer:
                parts = [cache.index_select(0, ids).reshape(tokens, -1) for cache in layer.caches]
                converted = self.transform.convert(*parts)
                if converted.shape != views[0].shape or converted.dtype != views[0].dtype:
                    return -1
                views[0].copy_(converted)
            else:
                (cache,) = layer.caches
                converted = self.transform.convert(*views)
                if converted.shape != (tokens, cache.shape[-1]) or converted.dtype != cache.dtype:
                    return -1
                cache.index_copy_(0, ids, converted.reshape(count, *cache.shape[1:]))
        finally:
            # Finish device work before WRITE or page release, including on failure.
            if self.stream is not None:
                self.stream.synchronize()

        return submit(staging_addrs, peer_addrs, sizes) if self.producer else 0
