# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Eager branch transactions for QSA tree verification.

Sibling queries use the existing sparse indexer and GBSA against the same
parent cache state. Only the accepted leaf is committed. This reference path
does not substitute dense attention for QSA and is intentionally eager-only.
"""

from dataclasses import replace
from typing import Any

import torch


class PageRowJournal:
    """Save one mutable row per request, not complete prefix cache pages."""

    def __init__(
        self, cache: torch.Tensor, slots: torch.Tensor, *, row_axis: int = 1, use_strided_row_copy: bool = False
    ):
        if row_axis not in (1, 2) or cache.ndim <= row_axis:
            raise ValueError("QSA journal requires a paged cache with row axis 1 or 2")
        self.cache = cache
        if type(use_strided_row_copy) is not bool:
            raise ValueError("use_strided_row_copy must be bool")
        self.use_strided_row_copy = use_strided_row_copy
        # The reference freezes blocks/rows below. Do not retain a mutable
        # caller slot mapping as the candidate's later journal addresses.
        self.row_copy_slots = slots.clone() if use_strided_row_copy else None
        self.last_row_copy_dispatch: Any = None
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
        if self.use_strided_row_copy:
            from vllm_ascend.ops.triton.qwen4_exp.qsa_row_copy import try_gather_qsa_rows

            assert self.row_copy_slots is not None
            self.last_row_copy_dispatch = try_gather_qsa_rows(self.cache, self.row_copy_slots, row_axis=self.row_axis)
            if self.last_row_copy_dispatch.supported:
                assert self.last_row_copy_dispatch.value is not None
                return self.last_row_copy_dispatch.value
        if self.row_axis == 1:
            return self.cache[self.blocks, self.rows]
        return self.cache[self.blocks, :, self.rows]

    def write(self, values: torch.Tensor) -> None:
        if self.use_strided_row_copy:
            from vllm_ascend.ops.triton.qwen4_exp.qsa_row_copy import try_scatter_qsa_rows_

            assert self.row_copy_slots is not None
            self.last_row_copy_dispatch = try_scatter_qsa_rows_(
                self.cache, self.row_copy_slots, values, row_axis=self.row_axis
            )
            if self.last_row_copy_dispatch.supported:
                return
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

    def __init__(self, layer: Any, batch: Any, tree: Any, *, use_strided_row_copy: bool = False):
        self.use_strided_row_copy = use_strided_row_copy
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
            local = (
                nodes[request]
                if isinstance(nodes, dict)
                else (nodes if nodes is not None else range(self.starts[request + 1] - self.starts[request]))
            )
            local = list(local)
            flat_rows.extend(self.starts[request] + node for node in local)
            lengths.append(len(local))
        rows = torch.tensor(flat_rows, dtype=torch.long, device=device)
        qsl_cpu = [0]
        for length in lengths:
            qsl_cpu.append(qsl_cpu[-1] + length)
        qsl = torch.tensor(qsl_cpu, dtype=raw.query_start_loc.dtype, device=device)
        token_to_req = torch.repeat_interleave(
            torch.arange(len(requests), device=device),
            torch.tensor(lengths, device=device),
            output_size=len(flat_rows),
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
                raise ValueError("QSA tree transactions cannot use MTP prefill row compaction")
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
            PageRowJournal(
                cache,
                main.slot_mapping,
                row_axis=layer._qsa_tree_row_axis,
                use_strided_row_copy=self.use_strided_row_copy,
            )
            for cache in layer.kv_cache
        ]
        journals.append(
            PageRowJournal(
                layer.indexer.raw_key_cache.key_cache, raw.slot_mapping, use_strided_row_copy=self.use_strided_row_copy
            )
        )
        rope = layer.indexer.raw_key_cache.rope_position_cache
        if rope is not None:
            journals.append(PageRowJournal(rope, raw.slot_mapping, use_strided_row_copy=self.use_strided_row_copy))
        journals.append(
            PageRowJournal(
                layer.indexer.compressed_key_cache.kv_cache,
                compressed.slot_mapping,
                use_strided_row_copy=self.use_strided_row_copy,
            )
        )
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


class QSATreeRowJournal:
    """Snapshot unique mutable rows and retain their batch-request ownership.

    Siblings write the same logical positions. Journal each physical row once
    rather than issuing conflicting indexed writes or cloning prefix pages.
    Allocator CoW must already make every mutable row request-private.
    """

    def __init__(self, cache, slots, owners, *, row_axis=1, use_strided_row_copy: bool = False):
        valid = torch.nonzero(slots >= 0, as_tuple=False).flatten()
        slots, inverse = torch.unique(slots.index_select(0, valid), sorted=True, return_inverse=True)
        self.owners = torch.empty(slots.shape[0], dtype=torch.long, device=slots.device)
        # Duplicate destinations have the same owner by the private-tail
        # allocation contract, so this integer scatter is idempotent.
        self.owners.scatter_(0, inverse, owners.index_select(0, valid).long())
        self.rows = PageRowJournal(cache, slots, row_axis=row_axis, use_strided_row_copy=use_strided_row_copy)

    def restore_nodes(self, nodes):
        self.rows.commit(nodes.index_select(0, self.owners))

    def save_node(self):
        self.rows.save_leaf()

    def restore_initial(self):
        self.rows.restore_parent()


# TODO: Replace the node-serial reference when the sparse indexer and GBSA
# expose ancestor masks together with branch-local cache stores.
class QSAGeneralTreeStep(QSATerminalForkStep):
    """Correctness reference for per-request, runtime-generated parent trees.

    Each topologically ordered query executes the existing sparse indexer and
    GBSA from its own parent's cache snapshot. Snapshots contain only unique
    actual write rows. Shared committed prefix pages are never copied. This
    deliberately serializes the node axis, not requests, and remains eager-only.
    Runtime parent validation and RoPE depth adjustment belong to the existing
    SpecTreeInputs producer, as for PLE/GDN tree metadata.
    """

    def __init__(self, layer: Any, batch: Any, tree: Any, *, use_strided_row_copy: bool = False):
        self.use_strided_row_copy = use_strided_row_copy
        self.layer = layer
        self.batch = batch
        self.tree = tree
        parents = batch.spec_tree_parents
        if parents.ndim != 2 or parents.shape[0] < batch.num_reqs:
            raise ValueError("QSA runtime parents must have one matrix row per batch request")
        if parents.dtype not in (torch.int32, torch.int64):
            raise ValueError("QSA runtime parent indices must be integer tensors")
        self.slots = parents.shape[1]
        self.max_depth = int(getattr(tree, "max_depth", self.slots - 1))
        if not 0 <= self.max_depth < self.slots:
            raise ValueError("QSA maximum tree depth must fit its node budget")
        self.starts = batch.query_start_loc_np[: batch.num_reqs + 1].tolist()
        self.widths = [self.starts[i + 1] - self.starts[i] for i in range(batch.num_reqs)]
        if any(tree.counts_host[i] >= 0 and self.widths[i] > self.slots for i in range(batch.num_reqs)):
            raise ValueError("QSA tree query exceeds its allocated node budget")
        self.requests = [i for i in range(batch.num_reqs) if tree.counts_host[i] >= 0 and self.widths[i] > 0]
        self.ordinary = [i for i in range(batch.num_reqs) if tree.counts_host[i] < 0 and self.widths[i] > 0]
        self.journals: list[QSATreeRowJournal] = []
        self._request_indices = None

    def _make_tree_journals(self, metadata, positions):
        from vllm.models.qwen4_exp.common.qsa_indexer import circular_qsa_slot_mapping

        layer = self.layer
        _, _, view = self._stage(metadata, self.requests, None, positions)
        main = view[layer.layer_name]
        raw = view[layer.indexer.raw_key_cache.prefix]
        compressed = view[layer.indexer.compressed_key_cache.prefix]
        # A flattened tree is not a contiguous circular-ring write sequence.
        # Do not trim rows according to physical query offsets: many physical
        # nodes can have one logical depth and therefore one shared write row.
        raw_slots = circular_qsa_slot_mapping(
            raw.block_table, raw.token_to_req, raw.logical_positions, raw.storage_block_size
        )
        raw_slots = torch.where(main.slot_mapping >= 0, raw_slots, -1)
        owners = raw.token_to_req.long()
        journals = [
            QSATreeRowJournal(
                cache,
                main.slot_mapping,
                owners,
                row_axis=layer._qsa_tree_row_axis,
                use_strided_row_copy=self.use_strided_row_copy,
            )
            for cache in layer.kv_cache
        ]
        journals.append(
            QSATreeRowJournal(
                layer.indexer.raw_key_cache.key_cache, raw_slots, owners, use_strided_row_copy=self.use_strided_row_copy
            )
        )
        rope = layer.indexer.raw_key_cache.rope_position_cache
        if rope is not None:
            journals.append(QSATreeRowJournal(rope, raw_slots, owners, use_strided_row_copy=self.use_strided_row_copy))
        journals.append(
            QSATreeRowJournal(
                layer.indexer.compressed_key_cache.kv_cache,
                compressed.slot_mapping,
                owners,
                use_strided_row_copy=self.use_strided_row_copy,
            )
        )
        return journals

    def run(self, metadata, hidden_states, positions, output, kwargs):
        output.zero_()
        if self.ordinary:
            rows, selected_positions, view = self._stage(metadata, self.ordinary, None, positions)
            self._call(rows, selected_positions, view, hidden_states, output, kwargs)
        if not self.requests:
            return
        if hasattr(torch, "npu") and torch.npu.is_current_stream_capturing():
            raise ValueError("QSA general tree transactions require eager execution")
        if self.batch.spec_tree_parents.device != positions.device:
            raise ValueError("QSA runtime parents and query positions must be on the same device")
        raw = metadata[self.layer.indexer.raw_key_cache.prefix]
        depth_bound = min(self.max_depth, max(self.widths[request] for request in self.requests) - 1)
        if depth_bound + int(self.layer.indexer.compress_ratio) > raw.storage_block_size:
            raise ValueError("QSA tree raw ring must retain the complete path and open compression group")
        indices = torch.tensor(self.requests, dtype=torch.long, device=positions.device)
        parents = self.batch.spec_tree_parents.index_select(0, indices)
        self.journals = self._make_tree_journals(metadata, positions)
        self._request_indices = indices
        for node in range(max(self.widths[request] for request in self.requests)):
            active = [request for request in self.requests if self.widths[request] > node]
            present = torch.tensor(
                [self.widths[request] > node for request in self.requests], dtype=torch.bool, device=positions.device
            )
            parent = torch.where(present, parents[:, node], -1).long()
            for journal in self.journals:
                journal.restore_nodes(parent)
            rows, selected_positions, view = self._stage(metadata, active, [node], positions)
            self._call(rows, selected_positions, view, hidden_states, output, kwargs)
            for journal in self.journals:
                journal.save_node()
        for journal in self.journals:
            journal.restore_initial()

    def commit(self, path: torch.Tensor, num_sampled: torch.Tensor) -> None:
        if self._request_indices is None:
            return
        indices = self._request_indices
        counts = num_sampled.index_select(0, indices)
        selected_path = path.index_select(0, indices)
        end = selected_path.gather(1, (counts - 1).clamp(0, selected_path.shape[1] - 1).long()[:, None]).squeeze(1)
        end = torch.where(counts > 0, end, -1)
        for journal in self.journals:
            journal.restore_nodes(end)
