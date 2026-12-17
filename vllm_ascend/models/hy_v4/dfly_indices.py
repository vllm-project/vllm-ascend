# SPDX-License-Identifier: Apache-2.0
import torch


def build_reuse_indices(
    target_rows: torch.Tensor,
    anchor_positions: torch.Tensor,
    query_width: int,
    local_window: int,
    active: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Build logical context and causal query indices, without a history scan."""
    batch, topk = target_rows.shape
    rows = out[: batch * query_width].view(batch, query_width, -1)
    rows.fill_(-1)
    starts = anchor_positions[:, None] - local_window
    history = torch.where((target_rows >= 0) & (target_rows < starts), target_rows, -1)
    rows[:, :, :topk] = history[:, None, :]
    if local_window:
        window = starts + torch.arange(local_window, device=out.device)
        rows[:, :, topk : topk + local_window] = window.clamp(min=-1)[:, None, :]
    offsets = torch.arange(query_width, device=out.device)
    block = anchor_positions[:, None] + offsets
    causal = offsets[None, :] <= offsets[:, None]
    rows[:, :, topk + local_window : topk + local_window + query_width] = torch.where(
        causal[None, :, :], block[:, None, :], -1
    )
    rows.masked_fill_(~active[:, None, None], -1)
    compact_sparse_indices(rows)


def compact_sparse_indices(rows: torch.Tensor) -> None:
    """Keep valid entries before padding for Ascend SFA compatibility.

    Target top-k padding can leave holes before valid query entries. Some
    SFA kernel paths terminate at padding and omit later query KV entries.
    Preserve the selected order while moving all padding to the tail.
    """
    valid = rows >= 0
    destinations = valid.cumsum(dim=-1) - 1
    packed = torch.zeros_like(rows)
    # Invalid entries add zero, so they cannot overwrite the last valid item.
    # Encode logical slot zero as one to distinguish it from padding.
    packed.scatter_add_(-1, destinations.clamp_min(0), torch.where(valid, rows + 1, 0))
    rows.copy_(packed.sub_(1))


class DFlyQueryBlock:
    """Keep one layer's speculative KV in the existing, private SFA workspace.

    The target owns the Resident write slots. Only history goes through the
    shared HiSparse resolver. Append local rows after it compacts history so
    eviction and Host mirroring never see the anchor or mask projections.
    """

    def __init__(
        self,
        width: int,
        logical: torch.Tensor,
        positions: torch.Tensor,
        latent: torch.Tensor,
        rope: torch.Tensor,
    ) -> None:
        count = logical.shape[0]
        if count % width or count > positions.numel():
            raise ValueError("DFly needs complete, request-major query blocks")
        self.width = width
        self.latent = latent.view(-1, latent.shape[-1])[:count]
        self.rope = rope.view(-1, rope.shape[-1])[:count]
        # build_reuse_indices packs every active row, including its own anchor.
        # Use the first position of each block, never the last verified token.
        anchors = positions[:count:width].view(-1, 1, 1)
        blocks = logical.view(-1, width, logical.shape[1])
        self.history = blocks.masked_fill(blocks >= anchors, -1).view_as(logical)
        self.active = logical[:, 0] >= 0

    def append(
        self, start: int, history_lengths: torch.Tensor, latent_out: torch.Tensor, rope_out: torch.Tensor
    ) -> torch.Tensor:
        """Append the causal prefix, even if an SFA chunk splits a request."""
        count = history_lengths.shape[0]
        rows = torch.arange(start, start + count, device=history_lengths.device)
        offsets = torch.arange(self.width, device=rows.device)
        local = rows % self.width
        sources = (rows - local)[:, None] + offsets
        lengths = torch.where(self.active[start : start + count], local + 1, 0)
        valid = offsets < lengths[:, None]
        columns = history_lengths.long()[:, None] + offsets
        for out, values in ((latent_out, self.latent), (rope_out, self.rope)):
            selected = values[sources].masked_fill(~valid[:, :, None], 0)
            out.view(count, -1, values.shape[-1]).scatter_(1, columns[:, :, None].expand_as(selected), selected)
        return history_lengths + lengths.to(history_lengths.dtype)
