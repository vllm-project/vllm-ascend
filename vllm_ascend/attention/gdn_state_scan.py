# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch reference for a parallel scan across GDN prefill chunks."""

import torch
import torch.nn.functional as F


def gdn_prefill_state_scan(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute chunk entry states, corrected values and final state in FP32.

    Use dense head-first WY inputs k [B, Hk, T, K], w [B, H, T, K],
    u [B, H, T, V] and initial_state [B, H, K, V]. The cumulative log
    gates g [B, H, T] restart at each chunk boundary.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    key_heads, value_heads = k.size(1), u.size(1)
    if not key_heads or not value_heads or value_heads % key_heads or w.size(1) != value_heads:
        raise ValueError("W and U must have the same positive number of heads divisible by the key head count")

    length = u.size(2)
    initial = initial_state.float().unsqueeze(2)
    if length == 0:
        return initial[:, :, :0], u.float(), initial.squeeze(2)

    pad = -length % chunk_size
    k, w, u, g = k.float(), w.float(), u.float(), g.float()
    if key_heads != value_heads:
        k = k.repeat_interleave(value_heads // key_heads, dim=1)
    if pad:
        k, w, u = (F.pad(x, (0, 0, 0, pad)) for x in (k, w, u))
        # Padded tokens contribute neither an update nor additional decay.
        g = F.pad(g, (0, pad), mode="replicate")
    k, w, u, g = (x.unflatten(2, (-1, chunk_size)) for x in (k, w, u, g))

    # Factor S' = exp(g_last) S + K^T D (U - W S) into A S + B.
    last = g[..., -1:]
    weighted_keys = k.transpose(-1, -2) * (last - g).exp().unsqueeze(-2)
    identity = torch.eye(k.size(-1), device=k.device, dtype=k.dtype)
    transition = last.exp().unsqueeze(-1) * identity - weighted_keys @ w
    update = weighted_keys @ u

    # Inclusive scan. Each round composes the later map with the earlier
    # map from the previous round, doubling the covered prefix length.
    stride = 1
    while stride < transition.size(2):
        later = transition[:, :, stride:]
        merged = later @ update[:, :, :-stride] + update[:, :, stride:]
        update = torch.cat((update[:, :, :stride], merged), dim=2)
        transition = torch.cat((transition[:, :, :stride], later @ transition[:, :, :-stride]), dim=2)
        stride *= 2

    ends = transition @ initial + update
    h = torch.cat((initial, ends[:, :, :-1]), dim=2)
    v_new = (u - w @ h).flatten(2, 3)[:, :, :length]
    return h, v_new, ends[:, :, -1]
