# SPDX-License-Identifier: Apache-2.0
"""Weights used by the standalone hidden-only T1 residual draft export."""

import json
from collections import defaultdict
from collections.abc import Iterator

import torch
from safetensors import safe_open
from torch import nn
from transformers.utils import cached_file


def _gather_window_rows(cache: torch.Tensor, pages: torch.Tensor, lane: torch.Tensor) -> torch.Tensor:
    """Gather token rows without making a contiguous copy of the full paged cache."""
    num_pages, page_size, heads, dim = cache.shape
    row_size = heads * dim
    page_stride = cache.stride(0)
    if cache.stride()[1:] == (row_size, dim, 1) and page_stride >= page_size * row_size and page_stride % row_size == 0:
        # K/V can share interleaved or padded physical pages. Start at this
        # component's storage offset and skip the gaps using the real page pitch.
        pitch = page_stride // row_size
        rows = cache.as_strided(
            ((num_pages - 1) * pitch + page_size, heads, dim),
            (row_size, dim, 1),
        )
        indices = (pages * pitch + lane).flatten()
        return rows.index_select(0, indices).view(*pages.shape, heads, dim)
    # Head-first caches transposed to token order need not have dense token rows.
    return cache[pages, lane]


def anchor_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    anchors: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_tables: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """GQA over [anchor-window, anchor) and the whole live draft block, for each request.

    Q/K/V are [requests, slots, heads, dim]; pages are [pages, page_size, kv_heads, dim].
    The block K/V comes directly from this layer, while prior positions use verifier-derived K/V.
    """
    _, slots, q_heads, dim = query.shape
    kv_heads = key.shape[2]
    page_size = key_pages.shape[1]
    span = min(window, block_tables.shape[1] * page_size)
    offsets = torch.arange(-span, 0, device=query.device)
    # Bound temporary gathered K/V storage per layer, independently of serving batch size.
    chunk_size = max(1, (32 * 1024**2) // (2 * max(span, 1) * kv_heads * dim * key.element_size()))
    outputs = []
    for start in range(0, query.shape[0], chunk_size):
        batch = slice(start, start + chunk_size)
        pos = anchors[batch, None] + offsets
        columns = pos.clamp_min(0) // page_size
        table = block_tables[batch]
        pages = table.gather(1, columns.clamp_max(table.shape[1] - 1).long()).long()
        valid = (pos >= 0) & (columns < table.shape[1]) & (pages > 0)
        pages = pages.masked_fill(~valid, 0)
        lane = pos.remainder(page_size).long()
        invalid = ~valid[..., None, None]
        # Page zero is a sentinel; masked K/V must be finite before SDPA.
        context_keys = _gather_window_rows(key_pages, pages, lane).masked_fill_(invalid, 0)
        context_values = _gather_window_rows(value_pages, pages, lane).masked_fill_(invalid, 0)
        keys = torch.cat((context_keys, key[batch]), dim=1).transpose(1, 2)
        values = torch.cat((context_values, value[batch]), dim=1).transpose(1, 2)
        # Fold the grouped query heads into the query length so KV is never repeated.
        grouped = query[batch].reshape(-1, slots, kv_heads, q_heads // kv_heads, dim)
        grouped = grouped.transpose(1, 2).flatten(2, 3)
        mask = nn.functional.pad(valid, (0, slots), value=True)[:, None, None, :]
        output = nn.functional.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask)
        outputs.append(
            output.unflatten(2, (slots, q_heads // kv_heads)).transpose(1, 2).reshape(-1, slots, q_heads, dim)
        )
    return torch.cat(outputs)


class T1HiddenResidual(nn.Module):
    def __init__(self, hidden_size: int, rank: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)

    def forward(self, token_embedding: torch.Tensor, mtp_hidden: torch.Tensor) -> torch.Tensor:
        hidden = mtp_hidden.float()
        hidden = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + self.eps)
        return token_embedding + self.up(nn.functional.silu(self.down(hidden.to(token_embedding.dtype))))


def target_mtp_weights(model: str, revision: str | None, cache_dir: str | None) -> Iterator[tuple[str, torch.Tensor]]:
    """Read only the native MTP tensors on CPU, retaining the target checkpoint's HF names."""
    location = dict(revision=revision, cache_dir=cache_dir)
    index = cached_file(model, "model.safetensors.index.json", _raise_exceptions_for_missing_entries=False, **location)
    files: dict[str, list[str]] = defaultdict(list)
    if index is not None:
        with open(index, encoding="utf-8") as handle:
            for name, filename in json.load(handle)["weight_map"].items():
                if name.startswith("mtp."):
                    files[filename].append(name)
    else:
        files["model.safetensors"] = []

    found = False
    for filename, names in files.items():
        path = cached_file(model, filename, **location)
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in names or sorted(k for k in shard.keys() if k.startswith("mtp.")):  # noqa: SIM118
                found = True
                yield name.removeprefix("mtp."), shard.get_tensor(name)
    if not found:
        raise ValueError(f"T1 residual draft requires native mtp.* weights in the target checkpoint {model}")
