# SPDX-License-Identifier: Apache-2.0
"""Frozen pre-vectorization run from 29681afa; helpers remain unchanged."""

import torch

from vllm_ascend.models.qwen4_exp.tree_qsa_chain import UnsupportedChainTransaction


def serial_snapshot_run(self, metadata, hidden_states, positions, output, kwargs):
    """Restore only segment parents, retaining original per-node commit IDs.

    Mixed ordinary requests use the existing reference before any writes;
    otherwise a late unsupported segment could replay ordinary side effects.
    """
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
        cache.device.type != "cpu" and cache.is_floating_point() and cache.dtype != torch.bfloat16 for cache in caches
    ):
        raise UnsupportedChainTransaction("device chain transactions require BF16 floating caches")
    self.journals = self._make_tree_journals(metadata, positions)
    for journal in self.journals:
        journal.rows.leaves = [
            journal.rows.parent.clone() for _ in range(max(self.widths[request] for request in self.requests))
        ]
    paths = {request: self.plan.paths[request] for request in self.requests}
    owner_of = {request: owner for owner, request in enumerate(self.requests)}
    indices = torch.tensor(self.requests, dtype=torch.long, device=positions.device)
    try:
        for round_index in range(max(len(value) for value in paths.values())):
            selected = {
                request: paths[request][round_index] for request in self.requests if round_index < len(paths[request])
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
            # One host synchronization preserves both original conditions
            # and their error priority. No guard is deferred or removed.
            guard = int(valid.all().to(torch.int32) + (~alias).to(torch.int32) * 2)
            if not guard & 1:
                raise UnsupportedChainTransaction("chain logical positions are not consecutive")
            if not guard & 2:
                raise UnsupportedChainTransaction("a chain writes one physical cache row more than once")
            before = [journal.rows.read().clone() for journal in self.journals]
            self._call(rows, local_positions, view, hidden_states, output, kwargs)
            self.calls += 1
            for journal, old, writer in zip(self.journals, before, writers):
                final = journal.rows.read().clone()
                shape = (-1,) + (1,) * (final.ndim - 1)
                for request, path in selected.items():
                    owned = journal.owners == owner_of[request]
                    for node in path:
                        prefix = owned & (writer >= 0) & (writer <= node)
                        snapshot = torch.where(prefix.reshape(shape), final, old)
                        journal.rows.leaves[node] = torch.where(
                            owned.reshape(shape), snapshot, journal.rows.leaves[node]
                        )
        self._request_indices = indices
    finally:
        for journal in self.journals:
            journal.restore_initial()
