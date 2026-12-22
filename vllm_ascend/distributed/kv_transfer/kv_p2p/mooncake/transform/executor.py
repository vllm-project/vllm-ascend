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
            raise ValueError(f"Unexpected transform components for {name}")
        pages, tokens = caches[0].shape[:2]
        if (
            num_blocks <= 0
            or pages <= 0
            or not 0 < tokens <= _CHUNK_TOKENS
            or pages % num_blocks
            or pages * tokens != num_blocks * spec.block_size
        ):
            raise ValueError(f"Invalid transform page geometry for {name}")
        for cache, plane in zip(caches, local):
            if (
                cache.shape != (pages, tokens, 1, plane.width)
                or cache.dtype != plane.dtype
                or not cache[0].is_contiguous()
                or cache.stride(0) < tokens * plane.width
                or cache.device != caches[0].device
            ):
                raise ValueError(f"Incompatible local transform layout for {name}")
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
    ) -> None:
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
            raise ValueError(f"Incompatible remote transform layout or block count for {name}")
        if len(local_ids) == 0:
            return
        local = np.asarray(local_ids, dtype=np.int64)
        remote = np.asarray(remote_ids, dtype=np.int64)
        if (
            local.min() < 0
            or local.max() >= layer.caches[0].shape[0]
            or remote.min() < 0
            or remote.max() >= peer.num_blocks * scales[0]
        ):
            raise ValueError(f"Transform block outside registered cache for {name}")
        step = _CHUNK_TOKENS // tokens
        for start in range(0, len(local), step):
            end = start + step
            context = torch.npu.stream(self.stream) if self.stream is not None else nullcontext()
            with self.lock, torch.inference_mode(), context:
                try:
                    self._chunk(layer, local[start:end], remote[start:end], bases, strides, submit)
                except Exception:
                    # Even an exception must fence queued reads of the source
                    # and writes to the destination before V2 releases pages.
                    if self.stream is not None:
                        self.stream.synchronize()
                    raise

    def _chunk(self, layer, local, remote, bases, strides, submit):
        if self.buffer is None:
            raise RuntimeError("Missing registered kv_transform staging buffer")
        count = len(local)
        tokens = count * layer.page_tokens
        ids = torch.tensor(local, device=self.buffer.device)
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

        if self.producer:
            parts = [cache.index_select(0, ids).reshape(tokens, -1) for cache in layer.caches]
            converted = self.transform.convert(*parts)
            if converted.shape != views[0].shape or converted.dtype != views[0].dtype:
                raise ValueError("Unexpected kv_transform output")
            views[0].copy_(converted)
            if self.stream is not None:
                self.stream.synchronize()
        src, dst = (staging, peer) if self.producer else (peer, staging)
        ret = submit(np.concatenate(src), np.concatenate(dst), np.concatenate(lengths))
        if ret < 0:
            raise RuntimeError(f"Mooncake transform transfer failed with ret={ret}")
        if not self.producer:
            (cache,) = layer.caches
            converted = self.transform.convert(*views)
            if converted.shape != (tokens, cache.shape[-1]) or converted.dtype != cache.dtype:
                raise ValueError("Unexpected kv_transform output")
            converted = converted.reshape(count, *cache.shape[1:])
            cache.index_copy_(0, ids, converted)
            if self.stream is not None:
                self.stream.synchronize()
