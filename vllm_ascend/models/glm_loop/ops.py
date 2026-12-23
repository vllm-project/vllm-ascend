# SPDX-License-Identifier: Apache-2.0
"""Eager GLM Loop operations independent of the device backend."""

import torch


def window_indices(query_ends, key_lengths, rows: int, width: int):
    """Request-local causal positions for packed queries, including padding."""
    row = torch.arange(rows, device=query_ends.device, dtype=torch.int32)
    request = torch.searchsorted(query_ends.contiguous(), row, right=True)
    valid = request < query_ends.numel()
    request = request.clamp_max(query_ends.numel() - 1)
    position = key_lengths[request] - query_ends[request] + row
    indices = position[:, None] - torch.arange(width, device=row.device, dtype=row.dtype)
    return indices.masked_fill(~valid[:, None] | (indices < 0), -1).int().unsqueeze(1)


def merge_banks(anchor, window):
    """Combine two normalized SFA outputs using their per-head softmax statistics."""

    def unpack(result):
        out, maximum, total = result
        shape = (*out.shape[:2], 1)
        maximum = maximum.transpose(0, 1).reshape(shape).float()
        total = total.transpose(0, 1).reshape(shape).float()
        return out.float().masked_fill(total == 0, 0), maximum.masked_fill(total == 0, -torch.inf), total

    a, ma, sa = unpack(anchor)
    b, mb, sb = unpack(window)
    peak = torch.maximum(ma, mb).masked_fill((sa == 0) & (sb == 0), 0)
    wa = sa * (ma - peak).exp()
    wb = sb * (mb - peak).exp()
    return ((a * wa + b * wb) / (wa + wb).clamp_min(1)).to(anchor[0].dtype)


def run_loop(layout, layers, replay, gates, damp_beta, positions, hidden, aux_layers):
    """Run physical weights in logical order and snapshot committed residuals."""
    residual = None
    cycle_input = None
    beta = None
    aux = []
    for slot, physical in enumerate(layout.effective_to_physical):
        if slot in layout.region_boundaries:
            if residual is not None:
                hidden = hidden + residual
                residual = None
            if cycle_input is not None:
                hidden = cycle_input + beta * (hidden - cycle_input)
            if slot in layout.cycle_starts:
                # Fused add+norm may overwrite the residual in place.
                cycle_input = hidden.clone()
                beta = damp_beta(gates[layout.cycle_starts.index(slot)], cycle_input)

        if slot in aux_layers:
            aux.append(hidden.clone() if residual is None else hidden + residual)
        layer = replay[slot] if slot in replay else layers[physical]
        hidden, residual = layer(positions, hidden, residual)

    stream = hidden if residual is None else hidden + residual
    if layout.first_coda_slot == layout.effective_layers:
        stream = cycle_input + beta * (stream - cycle_input)
    if layout.effective_layers in aux_layers:
        aux.append(stream.clone())
    return stream, aux
