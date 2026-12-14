# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Stage contiguous runs of Host pages, then scatter to strided device pages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

_CHUNK = 1024
_PAGE_BYTES = 128 * C8_ROW_BYTES
# Matches kSmallAsyncCopyLimit in swap_blocks_batch.
_MAX_SEGMENTS = 16


@dataclass
class _Chunk:
    offsets: np.ndarray
    targets: np.ndarray
    sizes: np.ndarray
    destinations: np.ndarray


def _plan(host, destinations):
    order = np.argsort(host, kind="stable")
    ids = host[order]
    if np.any(np.diff(ids) == 0):
        return None
    chunks = []
    for start in range(0, len(ids), _CHUNK):
        pages = ids[start : start + _CHUNK]
        cuts = np.r_[0, np.flatnonzero(np.diff(pages) != 1) + 1]
        chunks.append(
            _Chunk(
                pages[cuts] * _PAGE_BYTES,
                cuts * _PAGE_BYTES,
                np.diff(np.r_[cuts, len(pages)]) * _PAGE_BYTES,
                destinations[order[start : start + _CHUNK]],
            )
        )
    return chunks


def allocate_staging(device):
    return torch.empty((2, _CHUNK, _PAGE_BYTES), device=device, dtype=torch.uint8)


class PageRestore:
    """One worker owns both buffers. Only its current stream submits H2D."""

    @classmethod
    def bind(cls, worker):
        # Shared MemFabric followers can have metadata-only CPU views.
        if not getattr(worker, "is_host_writer", False) or worker.kernel_block_size != 128:
            return None
        buffers = getattr(worker.cache_handles[0].runtime, "_ascend_restore_buffers", None)
        if buffers is None or not hasattr(worker, "device_caches"):
            return None
        layers = []
        for handle, source, dest in zip(worker.cache_handles, worker.host_caches, worker.device_caches, strict=True):
            runtime = handle.runtime
            group = runtime.device_group_index
            registration = getattr(runtime.registered_host_pool, "_hisparse_registration", None)
            if (
                registration is None
                or source.device.type != "cpu"
                or dest.device != buffers.device
                or source.shape[0] % 128
                or dest.shape[0] > np.iinfo(np.int32).max
                or dest.shape[-1] * dest.element_size() != C8_ROW_BYTES
                or dest.stride(-1) != 1
                or dest.stride(0) * dest.element_size() < _PAGE_BYTES
                or group < 0
            ):
                return None
            registration.address_of(source)
            layers.append((source, dest.view(torch.uint8), group))
        return cls(buffers, layers)

    def __init__(self, buffers, layers):
        self.buffers = buffers
        self.layers = layers
        self.writer = torch.Stream(device=buffers.device)
        self.stream = torch.accelerator.current_stream()
        self.failed = False

    def try_restore(self, worker, transfers):
        if self.failed:
            raise RuntimeError("Incomplete HiSparse restore, restart this worker.")
        if len(transfers) < 64 or worker.backend.is_current_stream_capturing():
            return False
        if torch.accelerator.current_stream() != self.stream:
            return False
        host = np.fromiter((t.host_block_id for t in transfers), dtype=np.int64, count=len(transfers))
        targets = np.asarray([t.device_block_ids for t in transfers], dtype=np.int64)
        if targets.ndim != 2 or host.min() < 0 or host.max() >= min(x.shape[0] // 128 for x, _, _ in self.layers):
            raise ValueError("Invalid HiSparse restore source or block table.")
        for group in {g for _, _, g in self.layers}:
            limit = min(d.shape[0] for _, d, g in self.layers if g == group)
            if group >= targets.shape[1] or targets[:, group].min() < 0 or targets[:, group].max() >= limit:
                raise ValueError("Invalid HiSparse restore destination.")
            if np.unique(targets[:, group]).size != len(host):
                return False
        chunks = _plan(host, targets)
        if chunks is None:
            return False
        try:
            self._submit(chunks)
            worker._record_transfer_completion(transfers, stream=self.stream)
        except BaseException:
            # Never replay a partially submitted transfer through Core. Drain
            # both streams before allowing the buffers to go out of scope.
            self.failed = True
            self.writer.synchronize()
            self.stream.synchronize()
            raise
        return True

    def _submit(self, chunks):
        consumed = [None, None]
        index = 0
        for chunk in chunks:
            count = len(chunk.destinations)
            rows = torch.from_numpy(
                np.vstack((np.arange(count), chunk.destinations.T, np.full(count, count))).astype(np.int32, order="C")
            ).to(self.buffers.device, non_blocking=True)
            with self.writer:
                rows.record_stream(self.writer)
            sizes = torch.from_numpy(chunk.sizes)
            targets = [torch.from_numpy(chunk.targets + buf.data_ptr()) for buf in self.buffers]
            for source, dest, group in self.layers:
                slot = index % 2
                if consumed[slot] is not None:
                    self.stream.wait_event(consumed[slot])
                src = torch.from_numpy(chunk.offsets + source.data_ptr())
                for i in range(0, sizes.numel(), _MAX_SEGMENTS):
                    part = slice(i, i + _MAX_SEGMENTS)
                    torch.ops._C_ascend.swap_blocks_batch(
                        src[part], targets[slot][part], sizes[part], 0, prefer_small_async=True
                    )
                # Publish the buffer only after the last part. One scatter
                # consumes the whole chunk, including a partial final page run.
                self.writer.wait_stream(self.stream)
                with self.writer:
                    self._scatter(self.buffers[slot], dest, rows, group)
                    consumed[slot] = self.writer.record_event()
                index += 1
        self.stream.wait_stream(self.writer)

    @staticmethod
    def _scatter(buffer, dest, rows, group):
        from vllm_ascend.ops.triton.hisparse import gather_rows_kernel

        target = rows[group + 1]
        gather_rows_kernel[(48, 1)](
            buffer.data_ptr(),
            dest,
            rows[0],
            target,
            rows[-1],
            target,
            target,
            target,
            HOST_ROWS=_CHUNK,
            HOT_ROWS=dest.shape[0],
            ROW_BYTES=_PAGE_BYTES,
            HOT_BLOCK=1,
            HOT_STRIDE_BYTES=dest.stride(0),
            TOP_K=_CHUNK,
            ATTENTION_BLOCK=1,
            HAS_ATTENTION=False,
            HAS_STATE=False,
            BLOCK=8192,
            PARALLEL_COLUMNS=48,
        )
