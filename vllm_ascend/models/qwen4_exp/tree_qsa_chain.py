# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager chain transactions with a per-forward topology plan."""

import json
from dataclasses import dataclass

import torch
from vllm.logger import logger

from .tree_qsa import QSAGeneralTreeStep


class UnsupportedChainTransaction(ValueError):
    """The reference transaction must handle this batch instead."""


def chain_segments(parents):
    if not parents:
        return ()
    if parents[0] != -1:
        raise ValueError("QSA chain plan requires parent=-1 at the root")
    children = [[] for _ in parents]
    for node, parent in enumerate(parents[1:], 1):
        if not 0 <= parent < node:
            raise ValueError("QSA chain plan requires parents before their children")
        children[parent].append(node)
    pending, paths = [0], []
    while pending:
        node, path = pending.pop(0), []
        while True:
            path.append(node)
            following = children[node]
            if not following:
                break
            pending.extend(following[1:])
            node = following[0]
        paths.append(tuple(path))
    return tuple(paths)


@dataclass(frozen=True)
class QSAChainPlan:
    parents: tuple[tuple[int, ...], ...]
    widths: tuple[int, ...]
    paths: tuple[tuple[tuple[int, ...], ...], ...]

    @classmethod
    def from_host(cls, parents, widths):
        widths = tuple(int(value) for value in widths)
        parents = tuple(tuple(int(value) for value in row[:width]) for row, width in zip(parents, widths))
        if len(parents) != len(widths) or any(len(row) != width for row, width in zip(parents, widths)):
            raise ValueError("QSA topology plan does not cover every actual query")
        return cls(parents, widths, tuple(chain_segments(row) for row in parents))


class QSAChainSegmentStep(QSAGeneralTreeStep):
    """Run native causal QSA on chains and reconstruct intermediate snapshots."""

    def __init__(self, layer, batch, tree, *, use_strided_row_copy=False, deferred_state_eligible=False):
        super().__init__(layer, batch, tree, use_strided_row_copy=use_strided_row_copy)
        self.plan = tree.qsa_chain_plan
        if self.plan is None or tuple(self.widths) != self.plan.widths:
            raise UnsupportedChainTransaction("missing or stale per-forward QSA topology plan")
        self.calls = 0
        self.deferred_state_eligible = deferred_state_eligible
        self.deferred_state = None

    def _writer_maps(self, view, selected):
        kinds = [self.layer.layer_name] * len(self.layer.kv_cache) + [self.layer.indexer.raw_key_cache.prefix]
        if self.layer.indexer.raw_key_cache.rope_position_cache is not None:
            kinds.append(self.layer.indexer.raw_key_cache.prefix)
        kinds.append(self.layer.indexer.compressed_key_cache.prefix)
        node_ids = torch.tensor(
            [node for path in selected.values() for node in path],
            dtype=torch.long,
            device=self.batch.spec_tree_parents.device,
        )
        mappings, by_kind, alias_checks = [], {}, []
        for journal, name in zip(self.journals, kinds):
            if name not in by_kind:
                target = journal.rows.blocks * journal.rows.block_size + journal.rows.rows
                source = view[name].slot_mapping.long()
                matches = (target[:, None] == source[None, :]) & (source[None, :] >= 0)
                # Keep the exact alias condition on device until the single
                # combined guard read in run(). A final value cannot reconstruct
                # an overwritten intermediate row.
                alias_checks.append((matches.sum(dim=1) > 1).any())
                by_kind[name] = torch.where(matches, node_ids[None, :], -1).max(dim=1).values
            # GeneralTree creates every K/V journal from the same main slots,
            # and raw-key/RoPE journals from the same raw slots. Their sorted
            # unique physical row IDs are identical even if row axes differ.
            mappings.append(by_kind[name])
        return mappings, torch.stack(alias_checks).any()

    def _stage_segment(self, metadata, selected, positions):
        rows, local_positions, view = self._stage(metadata, list(selected), selected, positions)
        logical = view[self.layer.indexer.raw_key_cache.prefix].logical_positions
        starts, cursor = [], 0
        for path in selected.values():
            starts.append(cursor)
            cursor += len(path)
        valid = torch.zeros(logical.numel(), dtype=torch.bool, device=logical.device)
        valid[torch.tensor(starts, dtype=torch.long, device=logical.device)] = True
        if logical.numel() > 1:
            valid[1:] |= logical[1:] == logical[:-1] + 1
        writers, alias = self._writer_maps(view, selected)
        # Preserve both original guards and their error priority in one read.
        guard = int(valid.all().to(torch.int32) + (~alias).to(torch.int32) * 2)
        if not guard & 1:
            raise UnsupportedChainTransaction("chain logical positions are not consecutive")
        if not guard & 2:
            raise UnsupportedChainTransaction("a chain writes one physical cache row more than once")
        return rows, local_positions, view, writers

    def _deferred_parents(self):
        if not self.deferred_state_eligible:
            return None
        width = self.widths[self.requests[0]]
        if width < 3:
            return None
        canonical = tuple(range(-1, width - 2))
        parents = []
        for request in self.requests:
            row = self.plan.parents[request]
            if self.widths[request] != width or row[:-1] != canonical or not 0 <= row[-1] < width - 2:
                return None
            parents.append(row[-1])
        return tuple(parents)

    def _run_deferred(self, metadata, hidden_states, positions, output, kwargs, parents):
        """Store two segment finals; reconstruct only the chosen prefix state."""
        width = self.widths[self.requests[0]]
        indices = torch.tensor(self.requests, dtype=torch.long, device=positions.device)
        main = {request: tuple(range(width - 1)) for request in self.requests}
        alternative = {request: (width - 1,) for request in self.requests}
        started = False
        try:
            rows, local_positions, view, writers = self._stage_segment(metadata, main, positions)
            started = True
            self._call(rows, local_positions, view, hidden_states, output, kwargs)
            self.calls += 1
            main_final = [journal.rows.read() for journal in self.journals]
            parent = torch.tensor(parents, dtype=torch.long, device=positions.device)
            for journal, final, writer in zip(self.journals, main_final, writers):
                limit = parent.index_select(0, journal.owners)
                prefix = (writer >= 0) & (writer <= limit)
                shape = (-1,) + (1,) * (final.ndim - 1)
                journal.rows.write(torch.where(prefix.reshape(shape), final, journal.rows.parent))
            rows, local_positions, view, _ = self._stage_segment(metadata, alternative, positions)
            self._call(rows, local_positions, view, hidden_states, output, kwargs)
            self.calls += 1
            alternative_final = [journal.rows.read() for journal in self.journals]
            self.deferred_state = (main_final, writers, alternative_final, width - 1)
            self._request_indices = indices
        except UnsupportedChainTransaction as error:
            if started:
                raise RuntimeError("Deferred QSA failed after cache mutation began") from error
            raise
        finally:
            for journal in self.journals:
                journal.restore_initial()

    def commit(self, path, num_sampled):
        if self.deferred_state is None:
            return QSAGeneralTreeStep.commit(self, path, num_sampled)
        indices = self._request_indices
        counts = num_sampled.index_select(0, indices)
        selected_path = path.index_select(0, indices)
        end = selected_path.gather(1, (counts - 1).clamp(0, selected_path.shape[1] - 1).long()[:, None]).squeeze(1)
        end = torch.where(counts > 0, end, -1)
        main_final, writers, alternative_final, alternative_node = self.deferred_state
        for journal, final, writer, alternative in zip(self.journals, main_final, writers, alternative_final):
            owner_end = end.index_select(0, journal.owners)
            shape = (-1,) + (1,) * (final.ndim - 1)
            prefix = (writer >= 0) & (writer <= owner_end)
            chosen = torch.where(prefix.reshape(shape), final, journal.rows.parent)
            chosen = torch.where((owner_end == alternative_node).reshape(shape), alternative, chosen)
            journal.rows.write(chosen)

    def run(self, metadata, hidden_states, positions, output, kwargs):
        """Restore only segment parents, retaining original per-node commit IDs.

        Mixed ordinary requests use the existing reference before any writes;
        otherwise a late unsupported segment could replay ordinary side effects.
        """
        self.deferred_state = None
        self._request_indices = None
        if self.ordinary:
            raise UnsupportedChainTransaction("mixed ordinary/tree queries retain the reference transaction")
        output.zero_()
        if not self.requests:
            return
        if hasattr(torch, "npu") and torch.npu.is_current_stream_capturing():
            raise UnsupportedChainTransaction("chain transactions require eager execution")
        raw = metadata[self.layer.indexer.raw_key_cache.prefix]
        depth_bound = min(self.max_depth, max(self.widths[request] for request in self.requests) - 1)
        if depth_bound + int(self.layer.indexer.compress_ratio) > raw.storage_block_size:
            raise UnsupportedChainTransaction("raw ring cannot retain the path and open compression group")
        caches = [*self.layer.kv_cache, self.layer.indexer.raw_key_cache.key_cache]
        rope = self.layer.indexer.raw_key_cache.rope_position_cache
        if rope is not None:
            caches.append(rope)
        caches.append(self.layer.indexer.compressed_key_cache.kv_cache)
        if any(not isinstance(cache, torch.Tensor) for cache in caches):
            raise UnsupportedChainTransaction("packed cache journals are unsupported")
        if any(
            cache.device.type != "cpu" and cache.is_floating_point() and cache.dtype != torch.bfloat16
            for cache in caches
        ):
            raise UnsupportedChainTransaction("device chain transactions require BF16 floating caches")
        self.journals = self._make_tree_journals(metadata, positions)
        deferred_parents = self._deferred_parents()
        if deferred_parents is not None:
            self._run_deferred(metadata, hidden_states, positions, output, kwargs, deferred_parents)
            return
        for journal in self.journals:
            journal.rows.leaves = [
                journal.rows.parent.clone() for _ in range(max(self.widths[request] for request in self.requests))
            ]
        paths = {request: self.plan.paths[request] for request in self.requests}
        indices = torch.tensor(self.requests, dtype=torch.long, device=positions.device)
        try:
            for round_index in range(max(len(value) for value in paths.values())):
                selected = {
                    request: paths[request][round_index]
                    for request in self.requests
                    if round_index < len(paths[request])
                }
                parent = torch.tensor(
                    [
                        self.plan.parents[request][selected[request][0]] if request in selected else -1
                        for request in self.requests
                    ],
                    dtype=torch.long,
                    device=positions.device,
                )
                for journal in self.journals:
                    journal.restore_nodes(parent)
                rows, local_positions, view, writers = self._stage_segment(metadata, selected, positions)
                before = [journal.rows.read().clone() for journal in self.journals]
                self._call(rows, local_positions, view, hidden_states, output, kwargs)
                self.calls += 1
                nodes = sorted({node for path in selected.values() for node in path})
                membership = torch.tensor(
                    [[node in selected.get(request, ()) for node in nodes] for request in self.requests],
                    dtype=torch.bool,
                    device=positions.device,
                )
                for journal, old, writer in zip(self.journals, before, writers):
                    final = journal.rows.read().clone()
                    shape = (-1,) + (1,) * (final.ndim - 1)
                    # All owners update disjoint rows. Update a node's complete
                    # batch snapshot once, instead of once per request while
                    # repeatedly traversing the same full journal tensor.
                    active = membership.index_select(0, journal.owners)
                    for column, node in enumerate(nodes):
                        owned = active[:, column]
                        prefix = owned & (writer >= 0) & (writer <= node)
                        snapshot = torch.where(prefix.reshape(shape), final, old)
                        journal.rows.leaves[node] = torch.where(
                            owned.reshape(shape), snapshot, journal.rows.leaves[node]
                        )
            self._request_indices = indices
        finally:
            for journal in self.journals:
                journal.restore_initial()


def _first_difference(actual, expected, *, exact):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {
            "kind": "shape_or_dtype",
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
            "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype),
        }
    if exact:
        # Cache snapshots include untouched initial rows: compare their bits,
        # including identical NaN payloads and signed zero, not float equality.
        actual, expected = actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        different = actual != expected
    else:
        different = ~torch.isclose(actual, expected, atol=0.01, rtol=0.01, equal_nan=True)
    if not bool(different.any()):
        return None
    index = tuple(int(value) for value in different.nonzero()[0].cpu().tolist())
    return {
        "kind": "bits" if exact else "numerical",
        "index": list(index),
        "actual": actual[index].item(),
        "expected": expected[index].item(),
    }


class QSAChainTransaction:
    """Default-off candidate; validate mode runs the real reference first."""

    def __init__(self, layer, batch, tree, mode, *, use_strided_row_copy=False, requests=None):
        self.layer, self.batch, self.tree, self.mode = layer, batch, tree, mode
        self.use_strided_row_copy = use_strided_row_copy
        self.deferred_state_eligible = mode == "enabled" and tree.qsa_deferred_state
        self.reference = QSAGeneralTreeStep(layer, batch, tree, use_strided_row_copy=use_strided_row_copy)
        if requests is not None:
            self.reference.requests = list(requests)
        self.requests = self.reference.requests
        self.selected = self.reference

    def _record(self, result):
        result.update(layer=self.layer.layer_name, mode=self.mode)
        self.tree.qsa_chain_results.append(result)
        if result.get("status") == "mismatch":
            logger.error("QSA_CHAIN_VALIDATION %s", json.dumps(result))
        elif self.mode == "validate":
            logger.info("QSA_CHAIN_VALIDATION %s", json.dumps(result))

    def run(self, metadata, hidden_states, positions, output, kwargs):
        if self.reference.ordinary:
            self.selected.run(metadata, hidden_states, positions, output, kwargs)
            self._record({"status": "fallback", "reason": "mixed ordinary/tree batch"})
            return
        reference_output, reference_gate = None, None
        if self.mode == "validate":
            reference_output = torch.empty_like(output)
            reference_kwargs = dict(kwargs)
            if kwargs.get("gate") is not None:
                reference_gate = kwargs["gate"].clone()
                reference_kwargs["gate"] = reference_gate
            self.reference.run(metadata, hidden_states, positions, reference_output, reference_kwargs)
        try:
            candidate = QSAChainSegmentStep(
                self.layer,
                self.batch,
                self.tree,
                use_strided_row_copy=self.use_strided_row_copy,
                deferred_state_eligible=self.deferred_state_eligible,
            )
            candidate.requests = self.requests
            candidate.ordinary = self.reference.ordinary
            candidate.run(metadata, hidden_states, positions, output, kwargs)
        except UnsupportedChainTransaction as error:
            self.selected = self.reference
            if reference_output is not None:
                output.copy_(reference_output)
                if reference_gate is not None:
                    kwargs["gate"].copy_(reference_gate)
            else:
                self.reference.run(metadata, hidden_states, positions, output, kwargs)
            self._record({"status": "fallback", "reason": str(error)})
            return
        self.selected = candidate
        result = {"status": "candidate", "calls": candidate.calls}
        if self.mode == "validate":
            difference = _first_difference(output, reference_output, exact=False)
            if difference is not None:
                difference.update(output="attention")
            if difference is None and reference_gate is not None:
                difference = _first_difference(kwargs["gate"], reference_gate, exact=False)
                if difference is not None:
                    difference.update(output="gate")
            if difference is None:
                if len(candidate.journals) != len(self.reference.journals):
                    difference = {"kind": "journal_count"}
            if difference is None:
                for journal_index, (actual, expected) in enumerate(zip(candidate.journals, self.reference.journals)):
                    if len(actual.rows.leaves) != len(expected.rows.leaves):
                        difference = {"kind": "snapshot_count", "journal": journal_index}
                        break
                    for name in ("blocks", "rows"):
                        difference = _first_difference(
                            getattr(actual.rows, name), getattr(expected.rows, name), exact=True
                        )
                        if difference is not None:
                            difference.update(output="journal_address", journal=journal_index, address=name)
                            break
                    if difference is not None:
                        break
                    for node, (a, b) in enumerate(zip(actual.rows.leaves, expected.rows.leaves)):
                        difference = _first_difference(a, b, exact=True)
                        if difference is not None:
                            difference.update(output="cache_snapshot", journal=journal_index, node=node)
                            break
                    if difference is not None:
                        break
            result.update(
                status="passed" if difference is None else "mismatch",
                output_atol=0.01,
                output_rtol=0.01,
                snapshots="bitwise",
                first_difference=difference,
            )
            self._record(result)
            if difference is not None:
                raise RuntimeError("QSA chain validation mismatch: " + json.dumps(result))
        else:
            self._record(result)

    def commit(self, path, num_sampled):
        self.selected.commit(path, num_sampled)
