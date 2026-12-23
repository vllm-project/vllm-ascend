# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read host Engram rows directly from the safetensors file backing a mapping.

Copying a host-offloaded table from the safetensors mmap faults the checkpoint
in one page at a time. For an unmodified private file mapping, read the rows
with parallel preadv instead. Every condition that could make the bytes differ
from the mapping falls back to the existing copy path.
"""

import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch
from vllm.logger import logger

_PREAD_CHUNK_BYTES = 32 << 20
_PREAD_THREADS = 8
_PAGEMAP_PRESENT = 1 << 63
_PAGEMAP_SWAPPED = 1 << 62
_PAGEMAP_FILE = 1 << 61


class _Region(NamedTuple):
    low: int
    high: int
    offset: int
    major: int
    minor: int
    inode: int
    path: str


def _pages_unwritten(lo: int, hi: int) -> bool:
    """Whether no page in ``[lo, hi)`` was copied on write."""
    page = mmap.PAGESIZE
    first, last = lo // page, (hi - 1) // page
    step = 1 << 20
    with open("/proc/self/pagemap", "rb") as pagemap:
        for start in range(first, last + 1, step):
            count = min(step, last + 1 - start)
            pagemap.seek(start * 8)
            entries = np.frombuffer(pagemap.read(count * 8), dtype=np.uint64)
            if entries.size != count:
                return False
            anonymous = (entries & np.uint64(_PAGEMAP_PRESENT | _PAGEMAP_FILE)) == np.uint64(_PAGEMAP_PRESENT)
            if anonymous.any() or (entries & np.uint64(_PAGEMAP_SWAPPED)).any():
                return False
    return True


def _open_file_backing(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return ``(fd, byte offset)`` of the unmodified file mapping behind a CPU tensor."""
    if tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.numel() == 0 or not hasattr(os, "preadv"):
        return None
    lo = tensor.data_ptr()
    hi = lo + tensor.numel() * tensor.element_size()
    regions: list[_Region] = []
    try:
        # Path names are bytes. surrogateescape preserves non-UTF-8 names for os.open.
        with open("/proc/self/maps", errors="surrogateescape") as maps:
            for line in maps:
                fields = line.rstrip("\n").split(maxsplit=5)
                if len(fields) < 5:
                    continue
                low, high = (int(bound, 16) for bound in fields[0].split("-"))
                if low >= hi or high <= lo:
                    continue
                major, minor = (int(part, 16) for part in fields[3].split(":"))
                path = fields[5] if len(fields) > 5 else ""
                regions.append(_Region(low, high, int(fields[2], 16), major, minor, int(fields[4]), path))
    except (OSError, ValueError):
        return None
    if not regions or regions[0].low > lo or regions[-1].high < hi:
        return None
    first = regions[0]
    for previous, current in zip(regions, regions[1:]):
        if (
            current.low != previous.high
            or current.offset - previous.offset != current.low - previous.low
            or (current.major, current.minor, current.inode) != (first.major, first.minor, first.inode)
        ):
            return None
    if first.inode == 0 or not first.path:
        return None
    try:
        fd = os.open(first.path, os.O_RDONLY)
    except OSError:
        return None
    success = False
    try:
        stat = os.fstat(fd)
        same_file = (stat.st_ino, os.major(stat.st_dev), os.minor(stat.st_dev)) == (
            first.inode,
            first.major,
            first.minor,
        )
        if same_file and _pages_unwritten(lo, hi):
            success = True
            return fd, first.offset + (lo - first.low)
    except Exception:
        pass
    finally:
        if not success:
            os.close(fd)
    return None


def _pread_into(fd: int, offset: int, destination: torch.Tensor) -> None:
    """Fill a contiguous CPU tensor from ``fd`` with parallel preadv."""
    view = memoryview(destination.reshape(-1).view(torch.uint8).numpy())

    def read(start: int) -> None:
        done, end = start, min(start + _PREAD_CHUNK_BYTES, len(view))
        while done < end:
            count = os.preadv(fd, [view[done:end]], offset + done)
            if count == 0:
                raise EOFError(f"short read at byte {offset + done}")
            done += count

    workers = min(_PREAD_THREADS, max(1, (len(view) + _PREAD_CHUNK_BYTES - 1) // _PREAD_CHUNK_BYTES))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(read, range(0, len(view), _PREAD_CHUNK_BYTES)))


def _check_covers(fd: int, end: int, name: str) -> None:
    """Reject a truncated checkpoint before copying from its mapping could fault."""
    size = os.fstat(fd).st_size
    if size < end:
        raise RuntimeError(
            f"Engram {name}: checkpoint file is {size} bytes, but these rows end at byte {end}; "
            "the file was truncated during loading"
        )


def read_mapped_range(source: torch.Tensor, destination: torch.Tensor, name: str) -> bool:
    """Fill ``destination`` from the file backing ``source``.

    Return False when the caller must copy ``source`` instead: it is not an
    unmodified contiguous file mapping with the destination's layout, or a
    read failed while the file still covered the requested rows.
    """
    if destination.numel() == 0:
        return True
    if (
        source.device.type != "cpu"
        or destination.device.type != "cpu"
        or source.dtype != destination.dtype
        or source.shape != destination.shape
        or not source.is_contiguous()
        or not destination.is_contiguous()
    ):
        return False
    found = _open_file_backing(source)
    if found is None:
        return False
    fd, offset = found
    end = offset + destination.numel() * destination.element_size()
    try:
        _check_covers(fd, end, name)
        try:
            _pread_into(fd, offset, destination)
        except (OSError, EOFError) as exc:
            _check_covers(fd, end, name)
            logger.warning("Engram %s: preadv failed (%s); falling back to the mapping copy", name, exc)
            return False
    finally:
        os.close(fd)
    return True
