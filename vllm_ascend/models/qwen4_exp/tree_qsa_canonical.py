# SPDX-License-Identifier: Apache-2.0
"""Canonical-chain QSA using the native speculative visibility contract."""

import json

import torch
from vllm.logger import logger

from .tree_qsa import PageRowJournal, QSAGeneralTreeStep
from .tree_qsa_chain import (
    QSAChainPlan,
    QSAChainTransaction,
    UnsupportedChainTransaction,
    _first_difference,
    chain_segments,
)


class QSACanonicalChainStep(QSAGeneralTreeStep):
    """One causal call, without physically rolling back invisible future rows."""

    def eligible(self):
        plan = self.tree.qsa_chain_plan
        return (
            bool(self.requests)
            and not self.ordinary
            and (getattr(self, "request_subset", False) or len(self.requests) == self.batch.num_reqs)
            and plan is not None
            and plan.widths == tuple(self.widths)
            and all(plan.parents[request] == tuple(range(-1, self.widths[request] - 1)) for request in self.requests)
            and all(0 < self.widths[request] <= self.max_depth + 1 for request in self.requests)
        )

    def stage(self, metadata, positions):
        if not self.eligible():
            raise UnsupportedChainTransaction("whole local batch is not canonical")
        if positions.device.type == "npu" and torch.npu.is_current_stream_capturing():
            raise UnsupportedChainTransaction("canonical no-journal QSA requires eager execution")
        rows, local_positions, view = self._stage(metadata, self.requests, None, positions)
        raw = view[self.layer.indexer.raw_key_cache.prefix]
        ratio = int(self.layer.indexer.compress_ratio)
        if max(self.widths[request] for request in self.requests) - 1 + ratio > raw.storage_block_size:
            raise UnsupportedChainTransaction("native ring cannot retain committed open group plus lookahead")
        logical = raw.logical_positions
        starts, cursor = [], 0
        for request in self.requests:
            width = self.widths[request]
            starts.append(cursor)
            cursor += width
        valid = torch.zeros(logical.numel(), dtype=torch.bool, device=logical.device)
        valid[torch.tensor(starts, dtype=torch.long, device=logical.device)] = True
        if logical.numel() > 1:
            valid[1:] |= logical[1:] == logical[:-1] + 1
        if not bool(valid.all()):
            raise UnsupportedChainTransaction("canonical queries have nonconsecutive logical positions")
        return rows, local_positions, view

    def run(self, metadata, hidden_states, positions, output, kwargs):
        rows, local_positions, self.view = self.staged
        self.staged = None
        output.zero_()
        # Explicit tree metadata preserves the reference's connector behavior.
        self._call(rows, local_positions, self.view, hidden_states, output, kwargs)

    def commit(self, path, num_sampled):
        # Native linear QSA commits through accepted lengths/causal visibility.
        # Rejected future rows are overwritten before they can become visible.
        pass


class QSACanonicalTransaction:
    """Separate visible-state validator; never relaxes the snapshot validator."""

    def __init__(self, layer, batch, tree, mode, *, use_strided_row_copy=False, requests=None):
        self.layer, self.batch, self.tree, self.mode = layer, batch, tree, mode
        self.strided = use_strided_row_copy
        self.reference = QSAGeneralTreeStep(layer, batch, tree, use_strided_row_copy=use_strided_row_copy)
        self.candidate = QSACanonicalChainStep(layer, batch, tree, use_strided_row_copy=use_strided_row_copy)
        if requests is not None:
            self.reference.requests = list(requests)
            self.candidate.requests = list(requests)
            self.candidate.request_subset = True
        self.requests = self.reference.requests
        self.selected = self.reference
        self.canonical = False
        self.raw_checks = {}

    def _record(self, result):
        result.update(
            layer=self.layer.layer_name,
            mode=self.mode,
            compression_ratio=int(self.layer.indexer.compress_ratio),
            tree_requests=len(self.requests),
            request_indices=list(self.requests),
        )
        self.tree.qsa_canonical_results.append(result)
        if self.mode == "validate" or result.get("status") == "mismatch":
            logger.info("QSA_CANONICAL_VALIDATION %s", json.dumps(result))

    def _fallback(self, metadata, hidden_states, positions, output, kwargs, reason):
        if getattr(self.tree, "qsa_chain_mode", "off") != "off":
            self.selected = QSAChainTransaction(
                self.layer,
                self.batch,
                self.tree,
                self.tree.qsa_chain_mode,
                use_strided_row_copy=self.strided,
                requests=self.requests,
            )
            self.selected.reference.ordinary = self.reference.ordinary
        else:
            self.selected = self.reference
        self.selected.run(metadata, hidden_states, positions, output, kwargs)
        self._record({"status": "fallback", "reason": reason})

    def _kinds(self):
        kinds = ["main"] * len(self.layer.kv_cache) + ["raw"]
        if self.layer.indexer.raw_key_cache.rope_position_cache is not None:
            kinds.append("raw")
        kinds.append("compressed")
        return kinds

    def _capture_raw_rings(self, view):
        raw = view[self.layer.indexer.raw_key_cache.prefix]
        size = raw.storage_block_size
        blocks = raw.block_table[:, 0].long()
        slots = blocks[:, None] * size + torch.arange(size, device=blocks.device)[None, :]
        slots = torch.where(blocks[:, None] > 0, slots, -1).flatten()
        for index, (journal, kind) in enumerate(zip(self.reference.journals, self._kinds())):
            if kind == "raw":
                # Bounded per-request rings, never whole main/prefix pages.
                rows = PageRowJournal(journal.rows.cache, slots, use_strided_row_copy=self.strided)
                self.raw_checks[index] = (rows, slots, size)

    def run(self, metadata, hidden_states, positions, output, kwargs):
        if not self.candidate.eligible():
            self._fallback(metadata, hidden_states, positions, output, kwargs, "whole local batch is not canonical")
            return
        try:
            self.candidate.staged = self.candidate.stage(metadata, positions)
        except UnsupportedChainTransaction as error:
            self._fallback(metadata, hidden_states, positions, output, kwargs, str(error))
            return
        self.canonical = True
        reference_output, reference_gate = None, None
        if self.mode == "validate":
            reference_output = torch.empty_like(output)
            reference_kwargs = dict(kwargs)
            if kwargs.get("gate") is not None:
                reference_gate = kwargs["gate"].clone()
                reference_kwargs["gate"] = reference_gate
            self.reference.run(metadata, hidden_states, positions, reference_output, reference_kwargs)
            self._capture_raw_rings(self.candidate.staged[2])
        self.candidate.run(metadata, hidden_states, positions, output, kwargs)
        self.selected = self.candidate
        if self.mode == "validate":
            difference = _first_difference(output, reference_output, exact=False)
            if difference is None and reference_gate is not None:
                difference = _first_difference(kwargs["gate"], reference_gate, exact=False)
            if difference is not None:
                self._record({"status": "mismatch", "phase": "outputs", "first_difference": difference})
                raise RuntimeError("Canonical QSA output mismatch: " + json.dumps(difference))
            self._record(
                {"status": "outputs_passed_pending_commit", "calls": 1, "output_atol": 0.01, "output_rtol": 0.01}
            )
        else:
            self._record({"status": "candidate", "calls": 1})

    def _chosen(self, journal, counts):
        versions = torch.stack([journal.rows.parent, *journal.rows.leaves])
        owner_counts = counts.index_select(0, journal.owners)
        rows = torch.arange(journal.owners.numel(), device=counts.device)
        return versions[owner_counts, rows]

    def commit(self, path, num_sampled):
        if not self.canonical:
            self.selected.commit(path, num_sampled)
            return
        if self.mode != "validate":
            return  # Native linear cache visibility, deliberately no writes.
        indices = torch.tensor(self.requests, dtype=torch.long, device=path.device)
        counts = num_sampled.index_select(0, indices).long()
        widths = torch.tensor([self.reference.widths[request] for request in self.requests], device=path.device)
        if not bool(((counts >= 0) & (counts <= widths)).all()):
            raise RuntimeError("Canonical QSA accepted count exceeds actual query width")
        selected_path = path.index_select(0, indices)
        nodes = torch.arange(selected_path.shape[1], device=path.device)[None, :]
        if not bool(((nodes >= counts[:, None]) | (selected_path == nodes)).all()):
            raise RuntimeError("Canonical QSA accepted path is not a canonical prefix")
        view = self.candidate.view
        raw = view[self.layer.indexer.raw_key_cache.prefix]
        ratio = int(self.layer.indexer.compress_ratio)
        roots = raw.logical_positions.index_select(0, raw.query_start_loc[:-1].long())
        next_positions = roots + counts
        logical_nodes = torch.cat(
            [torch.arange(self.reference.widths[request], device=path.device) for request in self.requests]
        )
        source_accepted = logical_nodes < counts.index_select(0, raw.token_to_req.long())
        names = {"main": self.layer.layer_name, "compressed": self.layer.indexer.compressed_key_cache.prefix}
        difference = None
        checked_rows = 0
        for index, (journal, kind) in enumerate(zip(self.reference.journals, self._kinds())):
            expected = self._chosen(journal, counts)
            physical = journal.rows.blocks * journal.rows.block_size + journal.rows.rows
            if kind == "raw":
                ring, slots, size = self.raw_checks[index]
                matches = (slots[:, None] == physical[None, :]) & (slots[:, None] >= 0)
                found = matches.any(dim=1)
                if physical.numel():
                    replacement = expected.index_select(0, matches.long().argmax(dim=1))
                    shape = (-1,) + (1,) * (replacement.ndim - 1)
                    wanted = torch.where(found.reshape(shape), replacement, ring.parent)
                else:
                    wanted = ring.parent
                owner = torch.arange(len(self.requests), device=path.device).repeat_interleave(size)
                row = torch.arange(size, device=path.device).repeat(len(self.requests))
                stop = next_positions.index_select(0, owner)
                latest = stop - 1 - (stop - 1 - row).remainder(size)
                begin = stop - stop.remainder(ratio)
                visible = (slots >= 0) & (latest >= begin) & (latest < stop) & (latest >= 0)
                actual = ring.read()
            else:
                source_slots = view[names[kind]].slot_mapping.long()
                visible = (
                    (physical[:, None] == source_slots[None, :])
                    & source_accepted[None, :]
                    & (source_slots[None, :] >= 0)
                ).any(dim=1)
                actual, wanted = journal.rows.read(), expected
            checked_rows += int(visible.sum())
            difference = _first_difference(actual[visible], wanted[visible], exact=True)
            if difference is not None:
                difference.update(journal=index, cache_kind=kind)
                break
        result = {
            "status": "passed" if difference is None else "mismatch",
            "phase": "accepted_visible_state",
            "calls": 1,
            "accepted_counts": counts.cpu().tolist(),
            "checked_cache_rows": checked_rows,
            "first_difference": difference,
            "physical_future_rows_equal": "not required by native linear QSA",
        }
        self._record(result)
        if difference is not None:
            raise RuntimeError("Canonical QSA visible-cache mismatch: " + json.dumps(difference))


class QSAGroupedCanonicalTransaction:
    """Partition actual tree requests without changing global token/path IDs.

    Every child receives a private output/gate scratch: its zero_ and rollback
    cannot erase another group's output. Journals cover only that child's
    request-private mutable suffix; allocator CoW remains a prerequisite.
    """

    def __init__(self, layer, batch, tree, mode, *, use_strided_row_copy=False, split_ordinary=False):
        self.layer, self.batch, self.tree, self.mode = layer, batch, tree, mode
        self.strided = use_strided_row_copy
        self.reference = QSAGeneralTreeStep(layer, batch, tree, use_strided_row_copy=use_strided_row_copy)
        self.requests = self.reference.requests
        self.children = []
        self.fallback = None
        self.split_ordinary = getattr(tree, "qsa_mixed_ordinary_groups", split_ordinary)
        if self.split_ordinary and self.requests and self.reference.ordinary and tree.qsa_chain_plan is None:
            # record() clears this field for every forward. Only the first
            # layer builds the bounded mixed-batch topology; later layers reuse
            # it without another parents transfer. Ordinary queries can exceed
            # the tree budget and deliberately have no tree segments.
            host = batch.spec_tree_parents[: batch.num_reqs].detach().cpu().tolist()
            selected = set(self.requests)
            parents = tuple(
                tuple(host[request][:width]) if request in selected else ()
                for request, width in enumerate(self.reference.widths)
            )
            tree.qsa_chain_plan = QSAChainPlan(
                parents, tuple(self.reference.widths), tuple(chain_segments(row) for row in parents)
            )

    def _run_child(self, child, requests, metadata, hidden_states, positions, output, kwargs):
        scratch = torch.empty_like(output)
        child_kwargs = dict(kwargs)
        if kwargs.get("gate") is not None:
            child_kwargs["gate"] = kwargs["gate"].clone()
        child.run(metadata, hidden_states, positions, scratch, child_kwargs)
        rows = torch.tensor(
            [
                row
                for request in requests
                for row in range(self.reference.starts[request], self.reference.starts[request + 1])
            ],
            dtype=torch.long,
            device=output.device,
        )
        output.index_copy_(0, rows, scratch.index_select(0, rows))
        if kwargs.get("gate") is not None:
            kwargs["gate"].index_copy_(0, rows, child_kwargs["gate"].index_select(0, rows))
        self.children.append(child)

    def run(self, metadata, hidden_states, positions, output, kwargs):
        plan = self.tree.qsa_chain_plan
        if (
            (self.reference.ordinary and not self.split_ordinary)
            or plan is None
            or plan.widths != tuple(self.reference.widths)
        ):
            self.fallback = QSACanonicalTransaction(
                self.layer, self.batch, self.tree, self.mode, use_strided_row_copy=self.strided
            )
            self.fallback.run(metadata, hidden_states, positions, output, kwargs)
            return
        canonical = [
            request
            for request in self.requests
            if plan.parents[request] == tuple(range(-1, self.reference.widths[request] - 1))
            and 0 < self.reference.widths[request] <= self.reference.max_depth + 1
        ]
        branch = [request for request in self.requests if request not in canonical]
        if not self.reference.ordinary and (not canonical or not branch):
            self.fallback = QSACanonicalTransaction(
                self.layer, self.batch, self.tree, self.mode, use_strided_row_copy=self.strided
            )
            self.fallback.run(metadata, hidden_states, positions, output, kwargs)
            return
        output.zero_()
        if self.reference.ordinary:
            ordinary = QSAGeneralTreeStep(self.layer, self.batch, self.tree, use_strided_row_copy=self.strided)
            ordinary.requests = []
            self._run_child(ordinary, ordinary.ordinary, metadata, hidden_states, positions, output, kwargs)
        for requests, is_canonical in ((branch, False), (canonical, True)):
            if not requests:
                continue
            if is_canonical:
                child = QSACanonicalTransaction(
                    self.layer,
                    self.batch,
                    self.tree,
                    self.mode,
                    use_strided_row_copy=self.strided,
                    requests=requests,
                )
                child.reference.ordinary = []
                child.candidate.ordinary = []
            else:
                child = (
                    QSAChainTransaction(
                        self.layer,
                        self.batch,
                        self.tree,
                        getattr(self.tree, "qsa_chain_mode", "off"),
                        use_strided_row_copy=self.strided,
                        requests=requests,
                    )
                    if getattr(self.tree, "qsa_chain_mode", "off") != "off"
                    else QSAGeneralTreeStep(self.layer, self.batch, self.tree, use_strided_row_copy=self.strided)
                )
                if isinstance(child, QSAChainTransaction):
                    child.reference.ordinary = []
                else:
                    child.requests = requests
                    child.ordinary = []
            self._run_child(child, requests, metadata, hidden_states, positions, output, kwargs)

    def commit(self, path, num_sampled):
        if self.fallback is not None:
            self.fallback.commit(path, num_sampled)
        for child in self.children:
            child.commit(path, num_sampled)
