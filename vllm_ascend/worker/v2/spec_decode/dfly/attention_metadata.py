# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent C8 attention metadata; query K/V never write target storage."""

from typing import NamedTuple

import torch
from vllm.utils.math_utils import cdiv

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash.draft_paged_c8_attention import ATTENTION_BATCH_CHUNK
from vllm_ascend.ops.triton.hy_v4_flash.prepare_draft_c8_metadata import try_prepare_draft_c8_metadata
from vllm_ascend.utils import vllm_version_is

from .cache_config import mirror_specs, uses_c8_mirror


class DFlyAttentionMetadata(NamedTuple):
    """C8 gather state; query K/V stay temporary instead of writing target KV."""

    block_size: int
    block_table: torch.Tensor
    indices: torch.Tensor
    query_positions: torch.Tensor


def build_reuse_indices(target_rows, anchor, width, window, active):
    """Combine the target's recalled history with the causal draft block."""
    starts = anchor[:, None] - window
    history = target_rows.masked_fill((target_rows < 0) | (target_rows >= starts), -1)
    batch = target_rows.shape[0]
    local = starts + torch.arange(window, device=anchor.device)
    offsets = torch.arange(width, device=anchor.device)
    positions = anchor[:, None] + offsets
    query = positions[:, None, :].expand(batch, width, width)
    query = query.masked_fill(offsets[None, :] > offsets[:, None], -1)
    result = torch.cat(
        (
            history[:, None, :].expand(-1, width, -1),
            local.clamp_min(-1)[:, None, :].expand(-1, width, -1),
            query,
        ),
        dim=-1,
    )
    return result.masked_fill(~active[:, None, None], -1)


class DFlyAttentionMetadataBuilder:
    def __init__(self, draft, kv_layers, capacity, max_model_len, device):
        self.config = draft.config
        self.layer_names = tuple(layer.self_attn.layer_name for layer in draft.layers)
        self.kv_layers = kv_layers
        self.query_capacity = capacity
        self.max_model_len = max_model_len
        self.num_query_per_req = draft.query_width
        self.device = device
        self.query_block_tables: tuple[torch.Tensor, ...] | None = None
        self.query_indices: tuple[torch.Tensor, ...] | None = None

    def _init_attention_buffers(self):
        if self.query_block_tables is not None:
            return
        self.query_block_tables = tuple(
            torch.zeros(
                (self.query_capacity, cdiv(self.max_model_len, source.kv_cache.shape[2])),
                dtype=torch.int32,
                device=self.device,
            )
            for source in self.kv_layers
        )
        candidates = self.config.target_index_topk + (self.config.context_local_window or 0)
        self.query_indices = tuple(
            torch.full(
                (self.query_capacity, self.num_query_per_req, candidates + self.num_query_per_req),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            for _ in self.kv_layers
        )

    def build(self, positions, snapshots, target_metadata, active, source_rows, anchors, num_reqs, batch):
        """Update persistent C8 metadata before either eager execution or replay.

        Unlike upstream MLA, DFlyAttention gathers history and concatenates
        temporary query K/V. It must not create writable slots into target KV.
        Native attention lengths are bounded by the fixed candidate width and
        are computed from these indices, not by a captured host max_seq_len.
        """
        self._init_attention_buffers()
        assert self.query_block_tables is not None and self.query_indices is not None
        positions = positions[: batch * self.num_query_per_req].view(batch, self.num_query_per_req)
        metadata = {}
        for layer_name, snapshot, source, table, indices in zip(
            self.layer_names,
            snapshots,
            self.kv_layers,
            self.query_block_tables,
            self.query_indices,
            strict=True,
        ):
            current = None
            if num_reqs:
                target = target_metadata[source.layer_name]
                current = getattr(target, "block_table_tensor", None)
                if current is None:
                    current = target.block_table
            self._prepare_layer_metadata(
                snapshot, current, table, indices, active, source_rows, anchors, num_reqs, batch
            )
            metadata[layer_name] = DFlyAttentionMetadata(
                source.kv_cache.shape[2], table[:batch], indices[:batch], positions
            )
        return metadata

    def _prepare_layer_metadata(self, snapshot, current, table, indices, active, source_rows, anchors, num_reqs, batch):
        window = self.config.context_local_window or 0
        if num_reqs and self.device.type == "npu":
            if try_prepare_draft_c8_metadata(
                snapshot,
                current,
                table,
                indices,
                active,
                source_rows,
                anchors,
                num_reqs,
                batch,
                window,
            ):
                return

        # Active request slots are overwritten below. Clear only replay padding
        # so stale rows from a larger preceding batch cannot enter the graph.
        if num_reqs < batch:
            table[num_reqs:batch].zero_()
            indices[num_reqs:batch].fill_(-1)
        if num_reqs:
            table[:num_reqs].copy_(current[:num_reqs, : table.shape[1]])
            selected = build_reuse_indices(
                snapshot[source_rows[:num_reqs]],
                anchors[:num_reqs],
                self.num_query_per_req,
                window,
                active[:num_reqs],
            )
            indices[:num_reqs].copy_(selected)


def prepare_scratch_storage(config, sources, device):
    """Expose fixed scratch bytes to normal load/profile memory accounting.

    Core's builder models bytes_per_block * num_blocks, not a fixed intercept.
    Allocate only that fixed workspace while the draft loads. The native target
    allocator clears dfly_c8_cache before replacing it with its combined
    [target mirror | scratch] allocation, so these bytes are never double-owned.
    Per-block mirror bytes are accounted by DFlyKVCacheConfigBuilder instead.
    Explicit KV budgets retain Core semantics: fixed workspaces are model memory,
    while the KV budget covers target pages and their per-block mirrors.
    """
    if not uses_c8_mirror(config):
        return
    sources = {source.layer_name: source for source in sources}
    if vllm_version_is("0.34.0"):
        specs = {name: source.get_kv_cache_spec(config) for name, source in sources.items()}
    else:
        specs = {
            name: layer_config.spec
            for name, source in sources.items()
            if (layer_config := source.get_kv_cache_config(config)) is not None
        }
    mirrors = mirror_specs(config, specs)
    width = config.speculative_config.num_speculative_tokens + 1
    pages = min(
        ATTENTION_BATCH_CHUNK,
        config.scheduler_config.max_num_seqs,
        config.scheduler_config.max_num_batched_tokens // width,
    )
    for name, source in sources.items():
        if name not in mirrors:
            continue
        if not callable(getattr(source, "allocate_dfly_c8_cache", None)):
            raise ValueError("Packed C8 DFly requires a target mirror allocator")
        source.dfly_c8_scratch_pages = pages
        source.dfly_c8_cache = torch.empty(
            (pages * mirrors[name].block_size, C8_ROW_BYTES), dtype=torch.uint8, device=device
        )
