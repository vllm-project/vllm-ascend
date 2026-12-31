# SPDX-License-Identifier: Apache-2.0
"""Commit the accepted path before the draft model consumes target outputs."""

from typing import Protocol

import torch
from vllm.triton_utils import tl, triton

from .tree import AscendTreeState


class _KVCommitState(Protocol):
    path: torch.Tensor | None
    slot_mappings: torch.Tensor | None


# TODO(vllm-project/vllm#71962): [PATCH] Replace with _key_value_commit_kernel once it supports FA3 page strides.
@triton.jit
def _commit_rows(
    cache, slots, starts, path, page_stride, block_size, row_stride, width: tl.constexpr, tile: tl.constexpr
):
    row = tl.program_id(0)
    lane = tl.program_id(1) * tile + tl.arange(0, tile)
    start = tl.load(starts + row)
    # Parent ids increase along a path. Moving in ascending depth never
    # overwrites the source of a later move within this tile.
    for depth in range(1, width):
        node = tl.load(path + row * width + depth)
        if node > depth:
            src = tl.load(slots + start + node).to(tl.int64)
            dst = tl.load(slots + start + depth).to(tl.int64)
            valid = (lane < row_stride) & (src >= 0) & (dst >= 0)
            x = tl.load(cache + src // block_size * page_stride + src % block_size * row_stride + lane, valid, other=0)
            tl.store(cache + dst // block_size * page_stride + dst % block_size * row_stride + lane, x, valid)


# TODO(vllm-project/vllm#71962): [PATCH] Reuse KeyValueCommit once it handles Ascend FA3 page strides.
class AscendKeyValueCommit:
    def __init__(self, tree: _KVCommitState):
        self.tree = tree
        self.layers: dict[int, tuple[int, torch.Tensor]] = {}

    def bind_kv_caches(self, kv_config, caches):
        self.layers.clear()
        for i, group in enumerate(kv_config.kv_cache_groups):
            for name in group.layer_names:
                if name not in caches:
                    continue
                # The model state supplies the token-addressable planes of each layer.
                for cache in caches[name]:
                    if not cache[0, 0].is_contiguous() or cache.stride(1) != cache[0, 0].numel():
                        raise ValueError("MegaTree needs contiguous cache rows")
                    self.layers[cache.data_ptr()] = (i, cache)

    def commit(self, batch, num_sampled):
        path = self.tree.path
        slots = self.tree.slot_mappings
        assert path is not None and slots is not None
        for group, cache in self.layers.values():
            _commit_rows[(path.shape[0], triton.cdiv(cache.stride(1), 256))](
                cache,
                slots[group],
                batch.query_start_loc,
                path,
                cache.stride(0),
                cache.shape[1],
                cache.stride(1),
                path.shape[1],
                256,
            )


# TODO(vllm-project/vllm#71962): [PATCH] Reuse MambaCommit once it updates per-request GDN history indices.
class AscendMambaCommit:
    def __init__(self, tree: AscendTreeState):
        self.tree = tree

    def commit(self, batch, num_sampled):
        idx_mapping = batch.idx_mapping
        tree = self.tree
        path = tree.path
        assert path is not None
        n = idx_mapping.shape[0]
        taps = tree.width - 1
        depth = num_sampled[:n, None] - taps + tree.initial
        nodes = path.gather(1, depth.clamp_min(0).long())
        # The root follows the width-2 surviving prefix columns.
        history = taps - 1 + torch.where(depth >= 0, nodes, depth)
        # Prefill and root-only rows have no accepted draft nodes. Both use
        # the leading history columns, including unsampled chunked prefill.
        tree.history[idx_mapping] = torch.where(num_sampled[:n, None] <= 1, tree.initial, history).int()


# TODO(vllm-project/vllm#71962): [PATCH] Reuse _gather_accepted_rows once it handles batched positions and aux states.
def compact_draft_inputs(batch, path, hidden, aux):
    """Gather accepted target rows in path order, leaving prefill untouched."""
    # num_tokens excludes graph padding. Truncating a live row would desynchronize KV and the next draft.
    if any(t is not None and t.shape[0] < batch.num_tokens for t in (hidden, *(aux or ()), batch.positions)):
        raise ValueError("Tree compaction requires every live target row")
    tokens = torch.arange(batch.num_tokens, device=path.device)
    starts = batch.query_start_loc[: batch.num_reqs + 1]
    rows = torch.bucketize(tokens, starts[1:].long(), right=True)
    depth = tokens - starts[rows]
    node = path[rows, depth.clamp_max(path.shape[1] - 1)]
    source = torch.where((depth < path.shape[1]) & (node > 0), starts[rows] + node, tokens)
    for tensor in [hidden, *(aux or [])]:
        if tensor is not None:
            tensor[: batch.num_tokens].copy_(tensor.index_select(0, source))
    positions = batch.positions
    positions[: batch.num_tokens].copy_(positions.index_select(0, source))
