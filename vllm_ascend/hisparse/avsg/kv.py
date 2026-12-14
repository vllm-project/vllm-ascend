"""Bind AVSG to the packed C8 Host destination already owned by PD."""

import torch
import torch_npu

from vllm_ascend.hisparse.c8 import compact_c8_indices


def mapped_source(host_rows, registration, page_size):
    pages = host_rows.view(-1, page_size, host_rows.size(-1))
    # address_of validates the entire CPU view against this rank's registration.
    address = registration.address_of(pages)
    storage = torch_npu._C._construct_storage_from_data_pointer(address, registration.device, pages.nbytes)
    return torch.empty(0, device=registration.device, dtype=pages.dtype).set_(storage, 0, pages.size(), pages.stride())


class AVSGPlanGroup:
    def __init__(self, layer):
        self.table = hot_table = layer.hot_block_table
        self.page_size = page_size = layer.hot.size(1)
        shape = (layer.max_num_reqs,)
        self.previous = hot_table.new_full(shape, -1)
        self.previous_source = hot_table.new_full((*shape, layer.source_block_table.size(1)), -1)
        self.state = hot_table.new_full(shape, -1)
        self.epochs = hot_table.new_full(shape, -1)
        self.hot_lengths = hot_table.new_full((hot_table.size(0),), hot_table.size(1) * page_size)
        self.status = hot_table.new_full((hot_table.size(0), 2 * hot_table.size(1) * page_size), -1)

    def plan(self, private_topk, source_table, lengths, ends, padded):
        rows = ends.size(0)
        # Match overwrites its input. The caller owns this masked TopK temporary.
        remapped = private_topk.contiguous()
        _, mapping, count = torch.ops.custom.npu_avsg_match(
            self.table[:rows],
            self.status[:rows],
            remapped,
            source_table,
            lengths,
            ends,
            selection_topk_block_size=1,
            kv_block_size=self.page_size,
        )
        # Zero work for graph padding. The Match kernel owns all live MTP tags.
        count.masked_fill_(padded[:, None], 0)
        remapped.masked_fill_(padded[:, None, None], -1)
        # Paged C8 attention expects all valid slots before the -1 padding.
        slots = compact_c8_indices(remapped.flatten(1)).view_as(remapped)
        return slots, mapping, count
