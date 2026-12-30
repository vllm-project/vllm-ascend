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

from ..metadata import KVPageInfo
from ..page_mapping import LayerEntries, PageSpan
from . import FusedPullTransform, KVTransform, Plane
from .model_rules import CopyRows, TransformProfile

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
    transform: KVTransform | CopyRows
    info: KVPageInfo | None
    target: torch.Tensor | None

    @property
    def direct(self) -> bool:
        return isinstance(self.transform, CopyRows)

    @property
    def scratch_bytes(self) -> int:
        return self.transform.scratch_bytes if isinstance(self.transform, FusedPullTransform) else 0


class TransformExecutor:
    """Two aligned staging buffers per active worker; transport stays synchronous.

    Push gathers P pages and writes converted staging rows. Pull reads P rows
    into staging and scatters converted pages into D. Chunk N+1 is converted
    while chunk N is written or read; a buffer is reused only after the
    previous synchronous transfer (and its device work) completed.
    """

    def __init__(self, transform: KVTransform | TransformProfile, producer: bool):
        self.transform = transform
        self.producer = producer
        self.layers: dict[str, _Layer] = {}
        self.lock = threading.Lock()
        self.stream: Any = None
        self.buffers: list[torch.Tensor] = []
        self._fence_failed = False

    @property
    def uses_profile(self) -> bool:
        return isinstance(self.transform, TransformProfile)

    def handles(self, name: str) -> bool:
        return name in self.layers

    @property
    def modes(self) -> dict[str, str]:
        return {name: layer.transform.mode for name, layer in self.layers.items()}

    @property
    def page_info(self) -> dict[str, KVPageInfo]:
        return {n: layer.info for n, layer in self.layers.items() if layer.info is not None}

    def bind(self, name: str, spec: Any, caches: tuple[torch.Tensor, ...], num_blocks: int) -> bool:
        """Bind a convertible layer. Passthrough returns False; a mismatch on a
        configured transform raises so a bad layout never silently copies raw bytes."""
        info = None
        if isinstance(self.transform, TransformProfile):
            role, transform = self.transform.select(spec)
            info = KVPageInfo(role, getattr(spec, "tokens_per_state", 1))
        else:
            transform = self.transform
        layouts = transform.layouts(spec, self.producer)
        if layouts is None:
            if info is not None:
                raise ValueError(f"No matching encoding for {name}")
            return False
        src, dst = layouts
        local, remote = (src, dst) if self.producer else (dst, src)
        fused = isinstance(transform, FusedPullTransform)
        if not src or not dst or (not fused and len(dst) != 1) or any(p.width <= 0 for p in (*src, *dst)):
            raise ValueError(f"kv_transform {transform.mode}: invalid target for {name}")
        views = caches
        if fused and not self.producer:
            caches = caches[: len(local)]
        if len(caches) != len(local) or caches[0].ndim != 4:
            raise ValueError(f"kv_transform {transform.mode}: layer {name} cache count/rank mismatch")
        pages, tokens = caches[0].shape[:2]
        ratio = info.tokens_per_row if info else 1
        if (
            num_blocks <= 0
            or pages <= 0
            or ratio <= 0
            or not 0 < tokens <= _CHUNK_TOKENS
            or pages % num_blocks
            or pages * tokens * ratio != num_blocks * spec.block_size
            or (info and (pages != num_blocks or pages * tokens > 2**31))
        ):
            raise ValueError(f"kv_transform {transform.mode}: layer {name} page geometry mismatch")
        if isinstance(self.transform, TransformProfile) and self.transform.validate_spec:
            self.transform.validate_spec(spec, local)
        for cache, plane in zip(caches, local):
            if (
                cache.shape != (pages, tokens, 1, plane.width)
                or cache.dtype != plane.dtype
                or not cache[0].is_contiguous()
                or cache.stride(0) < tokens * plane.width
                or cache.device != caches[0].device
            ):
                raise ValueError(
                    f"kv_transform {transform.mode}: layer {name} does not match Plane({plane.width}, {plane.dtype})"
                )
        target = (
            transform.bind_target(views) if isinstance(transform, FusedPullTransform) and not self.producer else None
        )
        self.layers[name] = _Layer(caches, local, remote, tokens, transform, info, target)
        return True

    def allocate(self) -> list[torch.Tensor]:
        if self._fence_failed:
            raise RuntimeError("Cannot replace in-flight KV transform buffers")
        if not self.layers:
            raise ValueError("kv_transform: no convertible layer is bound")
        active = [layer for layer in self.layers.values() if not layer.direct]
        if not active:
            self.buffers = []
            return []
        device = active[0].caches[0].device
        if device.type != "cpu":
            self.stream = torch.npu.Stream(device=device)
        size = max(
            _CHUNK_TOKENS * (layer.scratch_bytes + sum(p.nbytes for p in layer.remote))
            + sum(p.dtype.itemsize - 1 for p in layer.remote)
            for layer in active
        )
        self.buffers = []
        for _ in range(_BUFFERS):
            storage = torch.empty(size + _ALIGNMENT, dtype=torch.uint8, device=device)
            offset = -storage.data_ptr() % _ALIGNMENT
            self.buffers.append(storage[offset : offset + size])
        self._warmup(device)
        return self.buffers

    def _warmup(self, device) -> None:
        if device.type != "npu":
            return
        self.stream.synchronize()
        seen = set()
        with torch.inference_mode(), torch.npu.stream(self.stream):
            for layer in self.layers.values():
                hook = layer.transform
                if hook.mode in seen or isinstance(hook, CopyRows):
                    continue
                seen.add(hook.mode)
                planes = layer.local if self.producer else layer.remote
                rows = layer.page_tokens
                parts = [torch.ones(rows, p.width, dtype=p.dtype, device=device) for p in planes]
                if isinstance(hook, FusedPullTransform):
                    assert layer.target is not None
                    scratch = torch.empty(rows * hook.scratch_bytes, dtype=torch.uint8, device=device)
                    slots = torch.arange(rows, dtype=torch.int32, device=device)
                    hook.convert_into(*parts, cache=torch.empty_like(layer.target[:1]), slots=slots, scratch=scratch)
                else:
                    hook.convert(*parts)
        self.stream.synchronize()

    def transfer_layer(
        self,
        name: str,
        entries: LayerEntries,
        peer,
        index: int,
        bases: list[int],
        *,
        read: Transfer,
        append_direct: Transfer,
    ) -> int:
        """Only a final destination may defer its READ until the bucket is flushed."""
        layer = self.layers[name]
        if peer.kv_transforms.get(name) != layer.transform.mode:
            return -1
        if isinstance(entries, dict):
            submit = append_direct if layer.direct else read
            for spans in entries.values():
                status = self.transfer_rows(name, spans, peer, index, bases, submit)
                if status < 0:
                    return status
        else:
            for _, local, remote in entries:
                status = self.transfer(name, local, remote, peer, index, bases, read)
                if status < 0:
                    return status
        return 0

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
        """Transfer whole V2 pages on the original Push or Pull path."""
        layer = self.layers[name]
        if layer.info is not None:
            raise ValueError("Missing mapped rows for a Pull profile")
        # validate_peer checked the static page descriptors before caching the peer.
        if len(local_ids) != len(remote_ids):
            return -1
        if len(local_ids) == 0:
            return 0
        local = np.asarray(local_ids, dtype=np.int64)
        remote = np.asarray(remote_ids, dtype=np.int64)
        if (
            local.min() < 0
            or local.max() >= layer.caches[0].shape[0]
            or remote.min() < 0
            or remote.max() >= peer.num_blocks * peer.block_size_scales[index][0]
        ):
            return -1
        step = _CHUNK_TOKENS // layer.page_tokens
        # Whole pages start at row zero and have a fixed length.
        chunks = ((local[i : i + step], remote[i : i + step], 0, None) for i in range(0, len(local), step))
        with self.lock:
            return self._pipeline(layer, chunks, bases, peer.block_strides[index], submit)

    def transfer_rows(
        self, name: str, spans: Sequence[PageSpan], peer: Any, index: int, bases: list[int], submit: Transfer
    ) -> int:
        """Pull mapped rows directly or convert them into the decoder's physical slots."""
        layer = self.layers[name]
        if self.producer or layer.info is None:
            raise ValueError("Row spans require a Pull profile")
        if not spans:
            return 0
        src_rows = peer.block_shapes[index][0][0]
        dst_rows = layer.page_tokens
        for src, so, dst, do, count in spans:
            if (
                not 0 <= src < peer.num_blocks
                or not 0 <= dst < layer.caches[0].size(0)
                or count <= 0
                or not 0 <= so <= src_rows - count
                or not 0 <= do <= dst_rows - count
            ):
                raise ValueError("Invalid KV page span")
        strides = peer.block_strides[index]
        if layer.direct:
            return self._copy_rows(layer, spans, bases, strides, submit)

        # No span can cross a page boundary on either peer.
        step = _CHUNK_TOKENS // min(src_rows, dst_rows)
        with self.lock:
            return self._pipeline(layer, _row_chunks(spans, dst_rows, step), bases, strides, submit)

    @staticmethod
    def _copy_rows(layer, spans, bases, strides, submit):
        # Deliver identical encodings directly into their final pages, excluding padding.
        (cache,) = layer.caches
        width = layer.local[0].nbytes
        stride = cache.stride(0) * cache.element_size()
        src, so, dst, do, counts = np.asarray(spans, dtype=np.uint64).T
        local = cache.data_ptr() + dst * stride + do * width
        remote = bases[0] + src * strides[0] + so * width
        return submit(local, remote, counts * width)

    def _pipeline(self, layer, chunks, bases, strides, submit) -> int:
        """Share staging and stream ordering for whole pages and mapped rows."""
        if self._fence_failed:
            raise RuntimeError("KV transform stream did not drain. Staging buffers are quarantined.")
        pending: tuple[Any, np.ndarray, np.ndarray, np.ndarray] | None = None
        try:
            for index, (local, page_ids, offsets, counts) in enumerate(chunks):
                buffer = self.buffers[index % len(self.buffers)]
                tokens = len(local) if layer.info else len(local) * layer.page_tokens
                views, staging_addrs, peer_addrs, sizes = self._stage(
                    layer, buffer, page_ids, bases, strides, tokens, offsets, counts
                )
                context = torch.npu.stream(self.stream) if self.stream is not None else nullcontext()
                with torch.inference_mode(), context:
                    ids = torch.tensor(local, device=buffer.device)
                    if self.producer:
                        parts = [cache.index_select(0, ids).reshape(tokens, -1) for cache in layer.caches]
                        converted = layer.transform.convert(*parts)
                        if converted.shape != views[0].shape or converted.dtype != views[0].dtype:
                            return -1
                        views[0].copy_(converted)
                    else:
                        # The transfer API takes (local, remote, lengths) for a read:
                        # read from the peer page into the local staging buffer.
                        read = submit(staging_addrs, peer_addrs, sizes)
                        if read < 0:
                            return read
                        if isinstance(layer.transform, FusedPullTransform):
                            layer.transform.convert_into(
                                *views, cache=layer.target, slots=ids, scratch=buffer[: tokens * layer.scratch_bytes]
                            )
                        else:
                            (cache,) = layer.caches
                            converted = layer.transform.convert(*views)
                            if converted.shape != (tokens, cache.shape[-1]) or converted.dtype != cache.dtype:
                                return -1
                            if layer.info is None:
                                cache.index_copy_(0, ids, converted.reshape(len(local), *cache.shape[1:]))
                            else:
                                cache[ids // layer.page_tokens, ids % layer.page_tokens] = converted.unsqueeze(1)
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
            if pending is not None:
                if pending[0] is not None:
                    pending[0].synchronize()
                if self.producer:
                    ret = submit(pending[1], pending[2], pending[3])
                    if ret < 0:
                        return ret
        finally:
            if self.stream is not None:
                try:
                    self.stream.synchronize()
                except Exception:
                    # Keep allocations alive, but never overwrite potentially in-flight DMA inputs.
                    self._fence_failed = True
                    raise
        return 0

    def _stage(self, layer, buffer, remote, bases, strides, tokens, offsets, counts):
        if not self.buffers:
            raise RuntimeError("kv_transform staging buffer is not allocated")
        count = len(remote)
        starts = (
            np.cumsum(counts) - counts if counts is not None else np.arange(count, dtype=np.uint64) * layer.page_tokens
        )
        views: list[torch.Tensor] = []
        staging: list[np.ndarray] = []
        peer: list[np.ndarray] = []
        lengths: list[np.ndarray] = []
        offset = tokens * layer.scratch_bytes
        for plane, base, stride in zip(layer.remote, bases, strides, strict=True):
            offset += -offset % plane.dtype.itemsize
            size = tokens * plane.nbytes
            view = buffer[offset : offset + size].view(plane.dtype).view(tokens, plane.width)
            views.append(view)
            offset += size
            staging.append(view.data_ptr() + starts * plane.nbytes)
            peer.append(base + remote.astype(np.uint64) * stride + offsets * plane.nbytes)
            lengths.append(
                counts * plane.nbytes
                if counts is not None
                else np.full(count, layer.page_tokens * plane.nbytes, dtype=np.uint64)
            )
        return views, np.concatenate(staging), np.concatenate(peer), np.concatenate(lengths)


def _row_chunks(spans: Sequence[PageSpan], page_rows: int, step: int):
    """Expand only the current chunk into int32 destination slots, including page gaps."""
    for start in range(0, len(spans), step):
        chunk = spans[start : start + step]
        pages, offsets, _, _, counts = np.asarray(chunk, dtype=np.uint64).T
        slots = np.concatenate(
            [np.arange(s.rows, dtype=np.int32) + (s.dst_block * page_rows + s.dst_offset) for s in chunk]
        )
        yield slots, pages, offsets, counts


def validate_peer(executor: TransformExecutor | None, peer, index: int) -> None:
    """Check all advertised owners before publishing the peer snapshot to V2."""
    name = peer.layer_names[index]
    layer = executor.layers.get(name) if executor is not None else None
    if layer is None:
        if name in peer.kv_transforms or name in peer.kv_page_info:
            raise ValueError(f"Unexpected peer transform for {name}")
        return
    if peer.kv_transforms.get(name) != layer.transform.mode or peer.kv_page_info.get(name) != layer.info:
        raise ValueError(f"KV transform or role mismatch for {name}")
    rows = peer.block_shapes[index][0][0] if layer.info else layer.page_tokens
    ratio = layer.info.tokens_per_row if layer.info else 1
    scales = peer.block_size_scales[index]
    if layer.info and (
        peer.group_indices[index] < 0 or peer.layer_dcp_sizes[index] != 1 or any(n != 1 for n in scales)
    ):
        raise ValueError(f"Expected an unsharded page per logical block for {name}")
    if (
        peer.num_blocks <= 0
        or not 0 < rows <= _CHUNK_TOKENS
        or len(scales) != len(layer.remote)
        or any(n <= 0 or n * rows * ratio != peer.layer_block_sizes[index] for n in scales)
    ):
        raise ValueError(f"Incompatible peer KV page geometry for {name}")

    sizes = [rows * p.nbytes for p in layer.remote]
    strides = peer.block_strides[index]
    if (
        peer.block_shapes[index] != [(rows, 1, p.width) for p in layer.remote]
        or peer.block_lens[index] != sizes
        or len(strides) != len(sizes)
        or any(step < size for step, size in zip(strides, sizes))
    ):
        raise ValueError(f"Incompatible peer KV component geometry for {name}")

    # Geometry is shared by the stage. Only base addresses vary by owner.
    owners = [
        worker.kv_caches_base_addr[index]
        for replica in peer.metadata_by_pcp_rank.values()
        for worker in replica.metadata_by_tp_rank.values()
        if index in worker.layer_indices
    ]
    if not owners or any(len(bases) != len(sizes) or min(bases) <= 0 for bases in owners):
        raise ValueError(f"Missing or invalid peer KV addresses for {name}")
