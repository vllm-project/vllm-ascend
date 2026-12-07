"""Bind AVSG to the packed C8 Host destination already owned by PD."""
from math import gcd

import torch
import torch_npu

from vllm_ascend.hisparse.c8 import c8_storage_view


def mapped_source(host_rows, registration, page_size):
    if host_rows.dtype != torch.int8 or host_rows.ndim != 2 or host_rows.size(-1) <= 0 or not host_rows.is_contiguous():
        raise ValueError("AVSG PD requires dense packed INT8 KV rows")
    pages = host_rows.view(-1, page_size, host_rows.size(-1))
    # address_of validates the entire CPU view against this rank's registration.
    address = registration.address_of(pages)
    storage = torch_npu._C._construct_storage_from_data_pointer(address, registration.device, pages.nbytes)
    return torch.empty(0, device=registration.device, dtype=pages.dtype).set_(storage, 0, pages.size(), pages.stride())


class AVSGPlanGroup:
    def __init__(self, hot_table, page_size, hot_page_stride):
        self.hot_page_stride = hot_page_stride
        self.table = hot_table
        self.page_size = page_size
        self.status = hot_table.new_full((hot_table.size(0), 2 * hot_table.size(1) * page_size), -1)

    def plan(self, private_topk, source_table, lengths, ends, active):
        rows = ends.size(0)
        lengths = torch.where(active, lengths, 0)
        # Match overwrites its input. The caller owns this masked TopK temporary.
        remapped = private_topk.contiguous()
        _, mapping, count = torch.ops.custom.npu_avsg_match(
            self.table[:rows], self.status[:rows], remapped, source_table, lengths, ends,
            selection_topk_block_size=1, kv_block_size=self.page_size, hot_page_stride=self.hot_page_stride,
        )
        # Zero work for graph padding. The Match kernel owns all live MTP tags.
        padded = torch.arange(remapped.size(0), device=ends.device) >= torch.where(active, ends, 0).amax()
        count.masked_fill_(padded[:, None], 0)
        remapped.masked_fill_(padded[:, None, None], -1)
        return remapped, mapping, count


class ReceivedKV:
    """One D layer; layers using the same indexer share the plan group."""

    def __init__(self, host_rows, registration, hot, group):
        self.source = mapped_source(host_rows, registration, group.page_size)
        flat, page, stride, _ = c8_storage_view(hot)
        if (hot.device != self.source.device or hot.dtype != self.source.dtype
                or hot.shape[1:] != self.source.shape[1:] or stride != group.hot_page_stride):
            raise ValueError("AVSG Host and Hot must have matching packed pages and Plan geometry")
        # Copy consumes dense three-dimensional views with a common power-of-two
        # tile. Its mapping already contains physical row IDs relative to each view.
        tile = gcd(flat.size(0), page)
        self.copy_hot = flat.view(-1, tile, hot.size(-1))
        self.copy_source = self.source.view(-1, tile, hot.size(-1))
        self.registration = registration
        self.hot = hot
        self.group = group
        self.empty_src = self.copy_source[:, :, :0]
        self.empty_dst = self.copy_hot[:, :, :0]
