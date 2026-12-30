# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch unaligned GDN commits that address the same physical layer slots."""

from dataclasses import dataclass

import torch

from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state

from ._lib import load_ops
from .commit import try_commit
from .verify import _supports_cache


def _key(meta):
    from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadata

    if type(meta) is not AscendGDNRecoverSSMMetadata:
        return None
    ctx, part, n = meta.recoverssm_context, meta.recoverssm_commit, meta.num_spec_decodes
    if (
        not n
        or n < 0
        or part is None
        or ctx is None
        or ctx.commit_layout is not None
        or ctx.spec_query_len != 6
        or not ctx.layer_caches
        or n > ctx.commit_plan.capacity
        or part.block_table is not None
        or part.block_size is not None
        or part.num_computed_tokens is not None
    ):
        return None
    device = ctx.layer_caches[0].checkpoint.device
    ids, offsets, rows = part.state_indices, part.query_start_loc, part.request_indices
    if (
        ids.ndim != 2
        or ids.size(0) < n
        or ids.size(1) == 0
        or ids.dtype != torch.int32
        or offsets.ndim != 1
        or offsets.numel() < n + 1
        or (rows is not None and (rows.ndim != 1 or rows.numel() < n))
        or any(
            t.device != device or t.dtype not in (torch.int32, torch.int64)
            for t in (ids, offsets, rows)
            if t is not None
        )
    ):
        return None
    # Equal layer counts alone are insufficient. Each slot must alias the
    # same pages, in the same order. The pool owns disjoint live block IDs.
    slots = []
    for cache in ctx.layer_caches:
        if not _supports_cache(*cache.state_pages(), 6):
            return None
        for t in cache.all_pages():
            if t.device != device:
                return None
            slots.append((t.data_ptr(), t.shape, t.stride(), t.dtype))
    return device, n, ctx.conv_history_len, ctx.conv_shared_dim_stride, tuple(slots)


def _plan(parts, counts, n):
    ids = torch.cat([p.state_indices[:n, 0] for p in parts])
    offsets = torch.stack([p.query_start_loc[: n + 1] for p in parts])
    if all(p.request_indices is None for p in parts):
        accepted = counts[:n].unsqueeze(0)
    else:
        identity = torch.arange(n, device=counts.device, dtype=torch.int32)
        rows = torch.cat([identity if p.request_indices is None else p.request_indices[:n] for p in parts])
        accepted = counts.index_select(0, rows).view(-1, n)
    lengths = torch.minimum(offsets[:, 1:] - offsets[:, :-1], accepted).clamp_(0, 6)
    return ids, lengths.to(torch.int32).flatten().contiguous()


@dataclass
class _Batch:
    groups: list

    def commit_recoverssm_state(self, counts):
        first = self.groups[0]
        ctx, n = first.recoverssm_context, first.num_spec_decodes
        if (
            counts.device == ctx.layer_caches[0].checkpoint.device
            and counts.ndim == 1
            and counts.numel() >= n
            and counts.dtype in (torch.int32, torch.int64)
        ):
            ids, lengths = _plan([m.recoverssm_commit for m in self.groups], counts, n)
            # try_commit validates every layer before writing. Convolution uses
            # independent pages. Never fall back after a successful state update.
            if try_commit(ctx.layer_caches, ids, lengths):
                compact_conv_state(
                    ctx.layer_caches[0].conv,
                    *ctx._conv_cache_address_stride_table.unbind(0),
                    ids,
                    lengths,
                    ids,
                    ids,
                    lengths,
                    conv_history_len=ctx.conv_history_len,
                    align_mode=False,
                    dim_stride=ctx.conv_shared_dim_stride,
                    null_block_id=0,
                )
                return
        for group in self.groups:
            group.commit_recoverssm_state(counts)


def batch_commits(step):
    """Preserve upstream handling for capture, aligned recovery and other backends."""
    if not step or len(step) < 2 or load_ops() is None:
        return step
    buckets = {}
    for meta in step:
        key = _key(meta)
        if key is None:
            return step
        buckets.setdefault(key, []).append(meta)
    return tuple(_Batch(group) if len(group) > 1 else group[0] for group in buckets.values())
