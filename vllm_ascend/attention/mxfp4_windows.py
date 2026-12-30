# SPDX-License-Identifier: Apache-2.0
"""Qwen GQA reference path. The 128-token sink is exactly one kernel page."""

import torch


def build_hadamard(device: torch.device, dtype: torch.dtype, seed: int = 1024) -> torch.Tensor:
    """Use an independent CPU generator so P and D agree without changing sampling RNG."""
    h = torch.ones((1, 1), device="cpu")
    for _ in range(8):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    sign = (
        torch.randint(0, 2, (2, 256, 1), device="cpu", generator=torch.Generator(device="cpu").manual_seed(seed)) * 2
        - 1
    )
    return (sign * h / 16).to(device=device, dtype=dtype).contiguous()


def rotate(t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Each contiguous group of eight Q heads shares its KV head's orthogonal transform."""
    assert t.ndim == 3 and t.shape[1] in (2, 16) and t.shape[2] == 256
    a = t.reshape(t.shape[0], 2, -1, 256).transpose(0, 1).reshape(2, -1, 256)
    b = torch.bmm(a, h)
    return b.reshape(2, t.shape[0], -1, 256).transpose(0, 1).reshape_as(t).contiguous()


def pack_static_v(value: torch.Tensor, reciprocal: torch.Tensor) -> torch.Tensor:
    """Encode E2M1 with ties away from zero, even channels in the low nibble."""
    scaled = value * reciprocal.reshape(1, 2, 256)
    magnitude = scaled.abs()
    codes = (scaled < 0).to(torch.uint8) * 8
    for midpoint in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        codes = codes + (magnitude >= midpoint).to(torch.uint8)
    return (codes[..., ::2] + codes[..., 1::2] * 16).contiguous()


def window_plan(cu, seq, bt, n, pitch, pages):
    """Map each TND row to disjoint BF16 slots and trim the causal FP4 middle.

    The kernel receives a dummy key when the middle is empty. Its output and
    LSE are ignored for those rows. All length arithmetic stays on device.
    """
    if pitch % 256 or pages * (pitch // 256) >= 2**31:
        raise ValueError("Invalid BF16 page pitch or int32 gather overflow")
    # Per query, recover its logical sequence and last visible token.
    i = torch.arange(n, device=cu.device, dtype=torch.int32)
    end = cu[1:].contiguous()
    rows = (i[:, None] >= end[None, :]).int().sum(1, dtype=torch.int32).clamp(max=len(seq) - 1)
    pos = (i + seq.index_select(0, rows) - end.index_select(0, rows)).clamp(min=0, max=bt.shape[1] * 128 - 1)
    j = torch.arange(384, dtype=torch.int32, device=cu.device)[None, :]
    loc = torch.where(j < 128, j, pos[:, None] + j - 383)
    valid = (loc <= pos[:, None]) & ((j < 128) | (loc >= 128))
    loc = torch.where(valid, loc, 0)
    col = rows[:, None] * bt.shape[1] + loc // 128
    p = bt.reshape(-1).index_select(0, col.reshape(-1)).view(n, 384).clamp(0, pages - 1)
    base = p * (pitch // 256) + loc % 128
    ids = torch.stack((base, base + 128), dim=1).reshape(-1).int()
    # Unused block-table entries are not safe addresses, even when ignored.
    table = torch.cat((bt[:, 1:], bt[:, :1]), dim=1)
    table = torch.where((seq <= 384)[:, None], bt[:, :1], table).contiguous()
    return ids, valid, pos, table, (seq - 384).clamp(min=1)


def merge_windows(q, cache, middle, lse, plan):
    """Combine normalized partial outputs with their natural-log partition sums."""
    ids, valid, pos, _, _ = plan
    n = len(q)

    def gather(c):
        pitch = c.stride(0) // 256
        raw = c.as_strided(((len(c) - 1) * pitch + 256, 256), (256, 1))
        return raw.index_select(0, ids).reshape(n * 2, 384, 256)

    q = q.reshape(n * 2, 8, 256)
    k = gather(cache[4])
    scores = torch.bmm(q, k.transpose(1, 2)).float().view(n, 16, 384) * (1 / 16)
    scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    h = scores.logsumexp(-1)
    weights = scores.softmax(-1).to(q.dtype).view(n * 2, 8, 384)
    v = gather(cache[5])
    hi = torch.bmm(weights, v).view(n, 16, 256).float()
    low = lse.transpose(0, 1).reshape(n, 16)
    use = pos[:, None] > 383
    alpha = torch.where(use, torch.sigmoid(low - h), 0.0).unsqueeze(-1)
    lo = torch.where(use.unsqueeze(-1), middle.float(), 0.0)
    return (hi + (lo - hi) * alpha).to(q.dtype)
