# SPDX-License-Identifier: Apache-2.0
"""Batch homogeneous block-table expansions without aliasing layer data."""

import torch
import triton
import triton.language as tl
from triton.runtime import driver


@triton.jit
def _expand_layer_tables(
    ptrs,
    rows,
    groups: tl.constexpr,
    cols: tl.constexpr,
    src_pitch: tl.constexpr,
    dst_pitch: tl.constexpr,
    ratio: tl.constexpr,
    pitch: tl.constexpr,
    tile: tl.constexpr,
):
    lanes = tl.arange(0, tile)
    for task in range(tl.program_id(0), groups * rows, tl.num_programs(0)):
        group = task // rows
        row = task % rows
        src = tl.load(ptrs + group).to(tl.pointer_type(tl.int32))
        dst = tl.load(ptrs + groups + group).to(tl.pointer_type(tl.int32))
        mask = lanes < cols * ratio
        block = tl.load(src + row * src_pitch + lanes // ratio, mask=mask, other=0)
        tl.store(dst + row * dst_pitch + lanes, block * pitch + lanes % ratio, mask=mask)


class TableBatch:
    """Pointers refer to graph-owned, stable tables. Rebuild if storage changes."""

    def __init__(self, pairs, addr, ratio, pitch):
        self.groups = len(pairs) // 2
        self.ratio = ratio
        self.pitch = pitch
        self.addr = addr
        x, y = pairs[:2]
        self.cols = x.shape[1]
        self.src_pitch = x.stride(0)
        self.dst_pitch = y.stride(0)
        self.ptrs = torch.tensor(self.addr[::2] + self.addr[1::2], dtype=torch.int64, device=x.device)
        self.cores = driver.active.utils.get_device_properties(x.device.index)["num_vectorcore"]

    def run(self, rows):
        _expand_layer_tables[(self.cores,)](
            self.ptrs,
            rows,
            self.groups,
            self.cols,
            self.src_pitch,
            self.dst_pitch,
            self.ratio,
            self.pitch,
            triton.next_power_of_2(self.cols * self.ratio),
        )


def map_target_tables(attn_groups, tables, targets):
    """Return stable output views for a compatible set, otherwise defer to vLLM."""
    entries = [
        (g, tables[i])
        for i, groups in enumerate(attn_groups)
        for g in groups
        if id(g) in targets and g.kernel_block_size is not None
    ]
    if len(entries) < 2:
        return {}
    first, table = entries[0]
    if table is None or table.ndim != 2 or first.kernel_block_size <= 0:
        return {}
    rows, cols = table.shape
    ratio = first.kv_cache_spec.block_size // first.kernel_block_size
    pitch = first.kernel_block_stride or ratio
    if not rows or not 0 < cols * ratio <= 2048 or table.device.type != "npu":
        return {}
    pairs = []
    outputs = {}
    for group, src in entries:
        if src is None or group.kernel_block_table is None or group.kernel_block_table.ndim != 3:
            return {}
        dst = group.kernel_block_table[0, :rows, : cols * ratio]
        if (
            src.dtype != torch.int32
            or dst.dtype != torch.int32
            or src.device != table.device
            or dst.device != table.device
            or src.shape != table.shape
            or src.stride() != table.stride()
            or src.stride(1) != 1
            or dst.stride(1) != 1
            or dst.shape != (rows, cols * ratio)
            or dst.stride(0) < cols * ratio
            or (pairs and dst.stride(0) != pairs[1].stride(0))
            or group.kv_cache_spec.block_size != group.kernel_block_size * ratio
            or (group.kernel_block_stride or ratio) != pitch
        ):
            return {}
        pairs.extend((src, dst))
        outputs[id(group)] = dst
    addr = tuple(t.data_ptr() for t in pairs)
    destinations = set(addr[1::2])
    if len(destinations) != len(entries) or not destinations.isdisjoint(addr[::2]):
        return {}
    owner = first.get_metadata_builder(0)
    batch = getattr(owner, "_ascend_table_batch", None)
    if (
        batch is None
        or batch.addr != addr
        or batch.cols != cols
        or batch.ratio != ratio
        or batch.pitch != pitch
        or batch.src_pitch != table.stride(0)
        or batch.dst_pitch != pairs[1].stride(0)
    ):
        batch = TableBatch(pairs, addr, ratio, pitch)
        owner._ascend_table_batch = batch
    batch.run(rows)
    return outputs
