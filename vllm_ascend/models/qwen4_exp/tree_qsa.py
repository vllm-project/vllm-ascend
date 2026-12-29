# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Eager branch transactions for QSA terminal-fork verification.

Sibling queries use the existing sparse indexer and GBSA against the same
parent cache state. Only the accepted leaf is committed. This reference path
does not substitute dense attention for QSA and is intentionally eager-only.
"""

from dataclasses import replace
from typing import Any

import torch


class PageRowJournal:
    """Save one mutable row per request, not complete prefix cache pages."""

    def __init__(self, cache: torch.Tensor, slots: torch.Tensor, *, row_axis: int = 1):
        if row_axis not in (1, 2) or cache.ndim <= row_axis:
            raise ValueError("QSA journal requires a paged cache with row axis 1 or 2")
        self.cache = cache
        self.row_axis = row_axis
        self.block_size = cache.shape[row_axis]
        self.valid = slots >= 0
        # Invalid owners must never race a real write to physical slot zero.
        # This reference path is eager-only, so compact the finite write set
        # once rather than issuing duplicate advanced-index assignments.
        self.valid_indices = torch.nonzero(self.valid, as_tuple=False).flatten()
        safe = slots.clamp_min(0).long()
        self.blocks = torch.div(safe, self.block_size, rounding_mode="floor")
        self.rows = safe.remainder(self.block_size)
        self.parent = self.read().clone()
        self.leaves: list[torch.Tensor] = []

    def read(self) -> torch.Tensor:
        if self.row_axis == 1:
            return self.cache[self.blocks, self.rows]
        return self.cache[self.blocks, :, self.rows]

    def write(self, values: torch.Tensor) -> None:
        blocks = self.blocks.index_select(0, self.valid_indices)
        rows = self.rows.index_select(0, self.valid_indices)
        values = values.index_select(0, self.valid_indices)
        if self.row_axis == 1:
            self.cache[blocks, rows] = values
        else:
            self.cache[blocks, :, rows] = values

    def restore_parent(self) -> None:
        self.write(self.parent)

    def save_leaf(self) -> None:
        self.leaves.append(self.read().clone())

    def commit(self, selected_leaf: torch.Tensor) -> None:
        if not self.leaves:
            self.restore_parent()
            return
        leaves = torch.stack(self.leaves)
        request = torch.arange(selected_leaf.shape[0], device=selected_leaf.device)
        selected = leaves[selected_leaf.clamp(min=0, max=len(self.leaves) - 1).long(), request]
        mask = (selected_leaf >= 0).reshape((-1,) + (1,) * (selected.ndim - 1))
        self.write(torch.where(mask, selected, self.parent))


def terminal_fork_depth(parents: tuple[int, ...]) -> int:
    """Return the spine depth, rejecting internal forks and malformed roots."""
    if not parents or parents[0] != -1:
        raise ValueError("QSA terminal tree requires a root with parent -1")
    fork = next((node for node in range(1, len(parents)) if parents[node] != node - 1), None)
    if fork is None:
        return len(parents) - 1
    depth = fork - 1
    if depth < 1 or any(parent != depth - 1 for parent in parents[depth:]):
        raise ValueError("QSA tree verification supports only terminal sibling leaves")
    return depth


class QSATerminalForkStep:
    """One layer's branch-local transaction for the current eager batch.

    APC ownership is established by the cache manager before this transaction:
    shared prefix pages are read-only, a partial-hit tail must already have
    completed its group-specific CoW, and raw rings are request-private.
    Journaling restores rejected writes; it cannot make a shared tail private.
    Prefix hits must align with the compression ratio so an empty private raw
    ring does not need the previous request's open compression group.
    """

    def __init__(self, layer: Any, batch: Any, tree: Any):
        self.layer = layer
        self.batch = batch
        self.tree = tree
        self.parents = tuple(tree.parents_host)
        self.depth = terminal_fork_depth(self.parents)
        self.slots = len(self.parents)
        self.leaf_width = self.slots - self.depth
        starts = batch.query_start_loc_np[: batch.num_reqs + 1].tolist()
        self.starts = starts
        widths = [starts[i + 1] - starts[i] for i in range(batch.num_reqs)]
        if any(tree.counts_host[i] >= 0 and widths[i] > self.slots for i in range(batch.num_reqs)):
            raise ValueError("QSA tree query exceeds its allocated node budget")
        # The scheduler can truncate the terminal leaf set. A chain prefix is
        # ordinary causal QSA, but even a partial multi-leaf prefix needs the
        # branch transaction; treating it as a flattened chain is incorrect.
        self.requests = [i for i in range(batch.num_reqs) if tree.counts_host[i] >= 0 and widths[i] > self.depth + 1]
        self.widths = widths
        self.ordinary = [i for i in range(batch.num_reqs) if i not in self.requests and starts[i + 1] > starts[i]]
        self.journals: list[PageRowJournal] = []
        self.spine_journals: list[PageRowJournal] = []
        self._request_indices: torch.Tensor | None = None

    def _stage(self, metadata, requests, nodes, positions):
        from vllm.models.qwen4_exp.common.qsa_indexer import (
            _logical_to_physical_qsa_slots,
            circular_qsa_slot_mapping,
            compressed_qsa_slot_mapping,
        )

        layer = self.layer
        main = metadata[layer.layer_name]
        raw = metadata[layer.indexer.raw_key_cache.prefix]
        compressed = metadata[layer.indexer.compressed_key_cache.prefix]
        device = positions.device
        req = torch.tensor(requests, dtype=torch.long, device=device)
        flat_rows = []
        lengths = []
        for request in requests:
            local = nodes if nodes is not None else range(self.starts[request + 1] - self.starts[request])
            local = list(local)
            flat_rows.extend(self.starts[request] + node for node in local)
            lengths.append(len(local))
        rows = torch.tensor(flat_rows, dtype=torch.long, device=device)
        qsl_cpu = [0]
        for length in lengths:
            qsl_cpu.append(qsl_cpu[-1] + length)
        qsl = torch.tensor(qsl_cpu, dtype=raw.query_start_loc.dtype, device=device)
        token_to_req = torch.repeat_interleave(
            torch.arange(len(requests), device=device), torch.tensor(lengths, device=device)
        )
        selected_positions = positions.index_select(-1, rows)
        logical = selected_positions[0] if selected_positions.ndim == 2 else selected_positions
        # A selected segment is one causal path, never the flattened tree.
        seq_lens = logical.index_select(0, qsl[1:].long() - 1) + 1
        main_table = main.block_table.index_select(0, req)
        raw_table = raw.block_table.index_select(0, req)
        compressed_table = compressed.block_table.index_select(0, req)
        main_slots = _logical_to_physical_qsa_slots(
            main_table, token_to_req, logical, layer.kv_cache[0].shape[layer._qsa_tree_row_axis]
        )
        mapped = main.slot_mapping.index_select(0, rows) >= 0
        main_slots = torch.where(mapped, main_slots, -1)
        ratio = int(layer.indexer.compress_ratio)
        raw_slots = circular_qsa_slot_mapping(
            raw_table, token_to_req, logical, raw.storage_block_size, query_start_loc=qsl
        )
        compressed_slots = compressed_qsa_slot_mapping(
            compressed_table, token_to_req, logical, compressed.storage_block_size, ratio
        )
        raw_slots = torch.where(mapped, raw_slots, -1)
        compressed_slots = torch.where(mapped, compressed_slots, -1)
        common = dict(
            seq_lens=seq_lens.to(raw.seq_lens.dtype),
            query_start_loc=qsl,
            token_to_req=token_to_req.to(raw.token_to_req.dtype),
            logical_positions=logical.to(raw.logical_positions.dtype),
            visible_blocks=((logical + 1) // ratio).clamp_min(0).to(raw.visible_blocks.dtype),
            common_slot_mapping=main_slots,
            num_actual_tokens=len(flat_rows),
            num_decodes=len(requests),
            num_decode_tokens=len(flat_rows),
            num_prefills=0,
            num_prefill_tokens=0,
            max_query_len=max(lengths),
            decode_query_len=max(lengths),
            k_work_metadata=raw.k_work_metadata.new_empty((0, 2)),
        )
        raw_view = replace(raw, block_table=raw_table, slot_mapping=raw_slots, **common)
        compressed_view = replace(compressed, block_table=compressed_table, slot_mapping=compressed_slots, **common)
        main_view = replace(
            main,
            num_actual_tokens=len(flat_rows),
            max_query_len=max(lengths),
            block_table=main_table,
            slot_mapping=main_slots,
        )
        main_view.qsa_request_plan = None
        main_view.qsa_request_cu_q = qsl.to(torch.int64)
        main_view.qsa_qli_decode = True
        return (
            rows,
            selected_positions,
            {
                layer.layer_name: main_view,
                layer.indexer.raw_key_cache.prefix: raw_view,
                layer.indexer.compressed_key_cache.prefix: compressed_view,
            },
        )

    def _call(self, rows, positions, metadata, hidden_states, output, kwargs):
        selected = {}
        for name, value in kwargs.items():
            if value is None or name == "prepared_input":
                selected[name] = None
            elif name == "select_rows":
                raise ValueError("QSA terminal trees cannot use MTP prefill row compaction")
            else:
                selected[name] = value.index_select(0, rows)
        local_output = output.new_empty((rows.shape[0], *output.shape[1:]))
        self.layer._run_qsa(
            hidden_states.index_select(0, rows),
            positions,
            output=local_output,
            _tree_metadata=metadata,
            **selected,
        )
        output.index_copy_(0, rows, local_output)
        if kwargs.get("gate") is not None:
            kwargs["gate"].index_copy_(0, rows, selected["gate"])

    def run(self, metadata, hidden_states, positions, output, kwargs):
        output.zero_()
        if self.ordinary:
            rows, selected_positions, view = self._stage(metadata, self.ordinary, None, positions)
            self._call(rows, selected_positions, view, hidden_states, output, kwargs)
        if not self.requests:
            return
        if hasattr(torch, "npu") and torch.npu.is_current_stream_capturing():
            raise ValueError("QSA terminal tree transactions require eager execution")
        layer = self.layer
        raw = metadata[layer.indexer.raw_key_cache.prefix]
        # Unique ring destinations let the batched spine's final rows encode
        # every prefix state. A narrower ring needs a different reference
        # algorithm; silently losing an earlier accepted row is incorrect.
        if self.depth + int(layer.indexer.compress_ratio) > raw.storage_block_size:
            raise ValueError("QSA tree raw ring must hold the spine, terminal leaf and open compression group")
        rows, selected_positions, view = self._stage(metadata, self.requests, range(self.depth), positions)
        self.spine_journals = self._make_journals(view)
        self._call(rows, selected_positions, view, hidden_states, output, kwargs)
        for journal in self.spine_journals:
            journal.save_leaf()
        _, _, leaf_metadata = self._stage(metadata, self.requests, [self.depth], positions)
        self.journals = self._make_journals(leaf_metadata)
        # All requests advance together; only the static leaf axis is a host
        # loop. No data-dependent device-to-host read selects a branch.
        for node in range(self.depth, self.slots):
            active = [request for request in self.requests if self.widths[request] > node]
            if not active:
                break
            for journal in self.journals:
                journal.restore_parent()
            rows, selected_positions, view = self._stage(metadata, active, [node], positions)
            self._call(rows, selected_positions, view, hidden_states, output, kwargs)
            for journal in self.journals:
                journal.save_leaf()
        for journal in self.journals:
            journal.restore_parent()
        self._request_indices = torch.tensor(self.requests, dtype=torch.long, device=positions.device)

    def _make_journals(self, metadata):
        layer = self.layer
        main = metadata[layer.layer_name]
        raw = metadata[layer.indexer.raw_key_cache.prefix]
        compressed = metadata[layer.indexer.compressed_key_cache.prefix]
        journals = [
            PageRowJournal(cache, main.slot_mapping, row_axis=layer._qsa_tree_row_axis) for cache in layer.kv_cache
        ]
        journals.append(PageRowJournal(layer.indexer.raw_key_cache.key_cache, raw.slot_mapping))
        rope = layer.indexer.raw_key_cache.rope_position_cache
        if rope is not None:
            journals.append(PageRowJournal(rope, raw.slot_mapping))
        journals.append(PageRowJournal(layer.indexer.compressed_key_cache.kv_cache, compressed.slot_mapping))
        return journals

    def commit(self, path: torch.Tensor, num_sampled: torch.Tensor) -> None:
        if self._request_indices is None:
            return
        indices = self._request_indices
        counts = num_sampled.index_select(0, indices)
        nodes = torch.arange(self.depth, device=indices.device).repeat(indices.shape[0])
        accepted_spine = nodes < counts.repeat_interleave(self.depth)
        spine_choice = torch.where(accepted_spine, 0, -1)
        for journal in self.spine_journals:
            journal.commit(spine_choice)
        accepted = counts > self.depth
        leaf = path.index_select(0, indices)[:, self.depth] - self.depth
        leaf = torch.where(accepted, leaf, -1)
        for journal in self.journals:
            journal.commit(leaf)
