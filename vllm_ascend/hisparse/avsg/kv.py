"""Bind AVSG to the packed C8 Host destination already owned by PD."""
import torch
import torch_npu


def mapped_source(host_rows, registration, page_size):
    if host_rows.dtype != torch.int8 or host_rows.ndim != 2 or host_rows.size(-1) <= 0 or not host_rows.is_contiguous():
        raise ValueError("AVSG PD requires dense packed INT8 KV rows")
    pages = host_rows.view(-1, page_size, host_rows.size(-1))
    # address_of validates the entire CPU view against this rank's registration.
    address = registration.address_of(pages)
    storage = torch_npu._C._construct_storage_from_data_pointer(address, registration.device, pages.nbytes)
    return torch.empty(0, device=registration.device, dtype=pages.dtype).set_(storage, 0, pages.size(), pages.stride())


class AVSGPlanGroup:
    def __init__(self, hot_table, page_size):
        self.table = hot_table
        self.page_size = page_size
        self.status = hot_table.new_full((hot_table.size(0), 2 * hot_table.size(1) * page_size), -1)
        self.active = hot_table.new_zeros((hot_table.size(0),), dtype=torch.bool)

    def plan(self, indices, source_table, lengths, ends):
        rows = ends.size(0)
        active = self.active[:rows]
        lengths = torch.where(active, lengths, 0)
        remapped = indices.clone(memory_format=torch.contiguous_format)
        _, mapping, count = torch.ops.custom.npu_avsg_match(
            self.table[:rows], self.status[:rows], remapped, source_table, lengths, ends,
            selection_topk_block_size=1, kv_block_size=self.page_size,
        )
        # Zero work for graph padding. The Match kernel owns all live MTP tags.
        padded = torch.arange(indices.size(0), device=ends.device) >= torch.where(active, ends, 0).amax()
        count.masked_fill_(padded[:, None], 0)
        remapped.masked_fill_(padded[:, None, None], -1)
        return remapped, mapping, count, lengths


class ReceivedKV:
    """One D layer; layers using the same indexer share the plan group."""

    def __init__(self, host_rows, registration, hot, group):
        self.source = mapped_source(host_rows, registration, group.page_size)
        if (hot.device != self.source.device or hot.dtype != self.source.dtype
                or hot.shape[1:] != self.source.shape[1:] or not hot.is_contiguous()):
            raise ValueError("AVSG hot cache must contain matching dense pages on this rank")
        self.registration = registration
        self.hot = hot
        self.group = group
        self.empty_src = hot.new_empty((self.source.size(0), group.page_size, 0))
        self.empty_dst = hot.new_empty((hot.size(0), group.page_size, 0))
