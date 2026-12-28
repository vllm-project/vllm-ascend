# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Merge identical reads in one live Mooncake batch. No state survives a transfer."""

import threading

import numpy as np
import torch
import triton
import triton.language as tl

from vllm_ascend.compilation.updatable_graph import launch_guard

_receiver = threading.local()


@triton.jit
def _scatter_live_pages(A, B, TILE: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(A + row).to(tl.pointer_type(tl.uint8))
    dst = tl.load(B + row).to(tl.pointer_type(tl.uint8))
    col = tl.arange(0, TILE)
    tl.store(dst + col, tl.load(start + col))


def plan(src, dst, size):
    # A key is scoped to the one remote Mooncake endpoint of this operation.
    # Coalesce only identical, whole, nonoverlapping physical ranges.
    # Source pages stay referenced at P until all requests acknowledge completion.
    if len(src) < 2 or (size == 0).any():
        return None
    order = np.lexsort((size, src))
    ss = src[order]
    ns = size[order]
    is_new = np.ones(len(order), dtype=bool)
    is_new[1:] = (ss[1:] != ss[:-1]) | (ns[1:] != ns[:-1])
    is_new |= (ns % 4096 != 0) | (ns < 4096)
    duplicate = ~is_new
    if not duplicate.any():
        return None
    ds = np.argsort(dst)
    if ((dst[ds[:-1]] + size[ds[:-1]]) > dst[ds[1:]]).any():
        return None
    # Unique transfers keep original order, including disjoint strided entries.
    keep = np.ones(len(src), dtype=bool)
    keep[order[duplicate]] = False
    ref = np.maximum.accumulate(np.where(is_new, np.arange(len(src)), 0))
    copies = (dst[order[ref[duplicate]]], dst[order[duplicate]], ns[duplicate])
    return (src[keep], dst[keep], size[keep]), copies


def scatter(copies, device):
    source, dest, sizes = copies
    # Each launch is made on a receiving thread's own stream. Finish all
    # local copies before the connector exposes any request from the batch.
    with torch.npu.device(device):
        if not hasattr(_receiver, "stream"):
            _receiver.stream = torch.npu.Stream(device=device)
        stream = _receiver.stream
        with launch_guard, torch.npu.stream(stream):
            for tile in (32768, 4096):
                count = sizes // tile
                if not count.any():
                    continue
                ids = np.repeat(np.arange(len(count)), count.astype(np.int64))
                starts = count.cumsum() - count
                off = (np.arange(len(ids), dtype=np.uint64) - starts[ids]) * np.uint64(tile)
                a = torch.from_numpy((source[ids] + off).view(np.int64)).to(device=device)
                b = torch.from_numpy((dest[ids] + off).view(np.int64)).to(device=device)
                _scatter_live_pages[(len(ids),)](a, b, TILE=tile)
                source = source + count * tile
                dest = dest + count * tile
                sizes = sizes % tile
        stream.synchronize()
