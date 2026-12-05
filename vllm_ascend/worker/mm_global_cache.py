#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""A small process-shared, disk-backed cache for multimodal encoder outputs."""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

_STALE_TMP_SECONDS = 3600
# Bound host memory retained by embeddings waiting for the disk writer. The
# disk quota does not bound this queue: misses keep producing CPU snapshots
# faster than the single writer can persist them.
_DEFAULT_MAX_PENDING_BYTES = 512 * 1024**2


class GlobalMMEmbeddingCache:
    """Store ViT embeddings keyed by the multimodal item hash.

    The cache is intentionally simple: one tensor file per item, LRU eviction
    by mtime, and best-effort behavior on corrupt or concurrently-written
    files. It is meant for repeated-image workloads and for sharing encoder
    results between independent vLLM processes.
    """

    def __init__(self, root: str, max_bytes: int, max_pending_bytes: int | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(0, max_bytes)
        self.max_pending_bytes = _DEFAULT_MAX_PENDING_BYTES if max_pending_bytes is None else max(0, max_pending_bytes)
        self._lock = threading.Lock()
        self._size = 0
        self._pending_bytes = 0
        self._inflight: set[str] = set()
        self._remove_stale_tmp_files()
        self._size = self._scan_size()
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _remove_stale_tmp_files(self) -> None:
        cutoff = time.time() - _STALE_TMP_SECONDS
        for path in self.root.glob("*.tmp"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                continue

    def _scan_size(self) -> int:
        total = 0
        for path in self.root.glob("*.pt"):
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def _path(self, mm_hash: str) -> Path:
        digest = hashlib.sha256(mm_hash.encode("utf-8")).hexdigest()
        return self.root / f"{digest}.pt"

    def get(self, mm_hash: str) -> torch.Tensor | None:
        path = self._path(mm_hash)
        if not path.exists():
            return None
        try:
            value = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            self._discard(path)
            return None
        if not isinstance(value, torch.Tensor) or value.numel() == 0:
            self._discard(path)
            return None
        with contextlib.suppress(OSError):
            os.utime(path, None)
        return value

    def _discard(self, path: Path) -> None:
        with contextlib.suppress(OSError):
            path.unlink()

    def _copy_to_cpu(self, value: torch.Tensor) -> tuple[torch.Tensor, object | None]:
        """Snapshot ``value`` to CPU and return an event the writer must wait on.

        ``non_blocking=True`` only queues a device-to-host copy. The returned
        CPU buffer must not be read until the recorded event has completed, so
        the background writer synchronizes it before serializing.
        """
        npu = getattr(torch, "npu", None)
        if value.device.type != "cpu" and npu is not None and hasattr(npu, "Event"):
            cpu_value = value.detach().to("cpu", non_blocking=True)
            event = npu.Event()
            event.record()
            return cpu_value, event
        # CPU input, or an accelerator without event support: use a blocking
        # copy so the buffer is complete before it is handed to the writer.
        return value.detach().to("cpu"), None

    def put(self, mm_hash: str, value: torch.Tensor) -> None:
        if self.max_bytes <= 0 or value.numel() == 0:
            return
        path = self._path(mm_hash)
        nbytes = value.numel() * value.element_size()
        with self._lock:
            if path.exists() or mm_hash in self._inflight:
                return
            if self._pending_bytes + nbytes > self.max_pending_bytes:
                return
            # Reserve before the copy so concurrent puts observe the pending
            # budget, and deduplicate keys that are still being written.
            self._inflight.add(mm_hash)
            self._pending_bytes += nbytes
        try:
            cpu_value, event = self._copy_to_cpu(value)
            self._executor.submit(self._write, mm_hash, path, cpu_value, event, nbytes)
        except Exception:
            self._release(mm_hash, nbytes)

    def _release(self, mm_hash: str, nbytes: int) -> None:
        with self._lock:
            self._inflight.discard(mm_hash)
            self._pending_bytes = max(0, self._pending_bytes - nbytes)

    def _write(self, mm_hash: str, path: Path, cpu_value: torch.Tensor, event: object | None, nbytes: int) -> None:
        try:
            if event is not None:
                # Without this wait, torch.save can serialize a partially
                # copied CPU buffer produced by an async D2H transfer.
                event.synchronize()  # type: ignore[attr-defined]
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                torch.save(cpu_value, tmp)
            except Exception:
                tmp.unlink(missing_ok=True)
                return
            try:
                os.replace(tmp, path)
            except OSError:
                tmp.unlink(missing_ok=True)
                return
            with self._lock:
                self._evict_locked()
        finally:
            self._release(mm_hash, nbytes)

    def flush(self) -> None:
        """Wait for queued writes to complete (tests and shutdown)."""
        self._executor.shutdown(wait=True)
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _evict_locked(self) -> None:
        if self.max_bytes <= 0:
            return
        entries = []
        total_size = 0
        for path in self.root.glob("*.pt"):
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append((stat.st_mtime, stat.st_size, path))
            total_size += stat.st_size
        self._size = total_size
        if self._size <= self.max_bytes:
            return
        entries.sort()
        for _, size, path in entries:
            if self._size <= self.max_bytes:
                break
            try:
                path.unlink()
            except OSError:
                continue
            self._size -= size
