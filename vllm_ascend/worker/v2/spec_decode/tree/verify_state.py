# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the target's packed sparse history from MRV2's remapped positions."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TreeShape:
    depth: int
    budget: int

    @property
    def target_query_len(self):
        return self.budget + 1


@dataclass(frozen=True)
class TreeMixedBatch:
    starts: tuple[int, ...]
    drafts: tuple[int, ...]
    linear_lengths: tuple[int, ...]

    @property
    def mixed(self):
        return any(self.linear_lengths)

    @classmethod
    def from_batch(cls, batch, budget):
        n = batch.num_reqs
        starts = tuple(map(int, batch.query_start_loc_np[: n + 1]))
        drafts = tuple(map(int, batch.num_draft_tokens_per_req[:n]))
        if n <= 0 or len(starts) != n + 1 or len(drafts) != n or starts[0] != 0 or starts[-1] != batch.num_tokens:
            raise ValueError("Invalid tree batch extents")
        phases = getattr(batch, "is_prefilling_np", None)
        if phases is not None and len(phases) < n:
            raise ValueError("Missing tree request phases")
        linear_lengths = []
        for i, (start, end, count) in enumerate(zip(starts, starts[1:], drafts)):
            size = end - start
            prompt = phases is not None and phases[i]
            if size <= 0 or count < 0 or count > budget or (count and not prompt and size != count + 1):
                raise ValueError("Expected one root and a topological draft prefix")
            if prompt:
                # A prompt tail can include placeholder drafts. Never publish
                # them as real prompt history or follow a reused slot's parents.
                remaining = int(batch.prefill_len_np[i]) - int(batch.num_computed_prefill_tokens_np[i])
                if remaining <= 0:
                    raise ValueError("Empty prompt phase in tree verification")
                linear_lengths.append(min(size, remaining))
            else:
                linear_lengths.append(0 if count else size)
        return cls(starts, drafts, tuple(linear_lengths))


def _ancestry(rows, roots, parent, depths, max_depth):
    """Absolute rows ordered root to leaf, with unused columns pointing to the root."""
    cursor = rows
    columns = []
    for level in range(max_depth, 0, -1):
        walk = depths >= level
        columns.append(torch.where(walk, cursor, roots))
        cursor = torch.where(walk, parent[cursor], cursor)
    return torch.stack([roots, *reversed(columns)], dim=1)


def _table_bindings(tables):
    return tuple((t.data_ptr(), t.shape, t.stride()) for t in tables)


def _capture_plan(batch, tables, shape):
    """Create the fixed-address input views read by the native target graph."""
    width = shape.target_query_len
    n = batch.num_tokens_after_padding
    r = batch.num_reqs_after_padding
    if r * width != n:
        raise ValueError("DSpark FULL capture requires a uniform verification batch")
    rows = torch.arange(n, device=batch.positions.device)
    zeros = torch.zeros_like(rows)
    valid = torch.zeros_like(rows, dtype=torch.bool)
    return dict(
        n=n,
        n_req=r,
        width=width,
        max_q=shape.depth + 1,
        mixed=False,
        tables=_table_bindings(tables),
        req_ids=rows // width,
        local=rows % width,
        query_start_loc=torch.arange(0, n + 1, width, dtype=torch.int32, device=rows.device),
        prefix=zeros[:r].clone(),
        start=zeros,
        positions=zeros.clone(),
        depths=zeros.clone(),
        parent=zeros.clone(),
        ancestors=rows.new_zeros((n, shape.depth + 1)),
        tree_rows=torch.ones_like(valid),
        token_valid=valid,
        req_valid=valid,
        linear_lengths=rows.new_zeros(r, dtype=torch.int32),
        records=[],
        rings=[],
    )


def _stage_plan(bucket, source, tables):
    if bucket["tables"] != _table_bindings(tables):
        raise RuntimeError("DSpark FULL block table binding changed")
    if source and (source["mixed"] or source["n"] != source["n_req"] * bucket["width"] or source["n"] > bucket["n"]):
        raise ValueError("Expected a uniform DSpark decode within the captured bucket")
    for key in ("prefix", "start", "positions", "depths", "parent", "ancestors", "token_valid", "req_valid"):
        dst = bucket[key]
        live = 0 if source is None else source[key].shape[0]
        if live:
            dst[:live].copy_(source[key])
        dst[live:].zero_()


class DSparkVerifyState:
    def __init__(self, shape, num_nodes):
        self.shape = shape
        self.num_nodes = num_nodes
        self.buckets = {}

    def reset(self):
        # A bound metadata view points back to its plan. Break that cycle
        # before profiling allocations are replaced with the real KV pool.
        for bucket in self.buckets.values():
            bucket.clear()
        self.buckets.clear()

    def prepare_step(self, batch, tables, *, capture, full):
        batch.tree_plan = None
        batch.tree_committed = False
        n = batch.num_tokens_after_padding
        if capture and not full:
            # Capture runs with runtime mode NONE. Warmup may prepare the
            # same descriptor twice, so bind the last preparation only.
            if n in self.buckets:
                self.buckets[n].clear()
            batch.tree_plan = self.buckets[n] = _capture_plan(batch, tables, self.shape)
            return
        if not batch.is_dummy and batch.num_draft_tokens:
            batch.tree_plan = self._live_plan(batch)
        if full:
            bucket = self.buckets[n]
            if batch.tree_plan is None and not batch.is_dummy:
                raise ValueError("DSpark FULL requires a verification batch")
            _stage_plan(bucket, batch.tree_plan, tables)
            if batch.tree_plan is not None:
                batch.tree_plan["bucket"] = bucket
            else:
                batch.tree_plan = bucket

    def _live_plan(self, batch):
        geometry = TreeMixedBatch.from_batch(batch, self.shape.budget)
        n, r, width = batch.num_tokens, batch.num_reqs, self.shape.target_query_len
        qsl = batch.query_start_loc[: r + 1]
        cu = batch.cu_num_logits[: r + 1]
        rows = torch.arange(n, device=qsl.device)
        if not geometry.mixed and n == r * width:
            owners = rows // width
        else:
            owners = torch.bucketize(rows, qsl[1:].long(), right=True)
        roots = qsl[owners].long()
        local = rows - roots
        linear = torch.zeros(r, device=qsl.device, dtype=torch.int32)
        if geometry.mixed:
            linear = torch.tensor(geometry.linear_lengths, device=qsl.device, dtype=torch.int32)
        drafted = self.num_nodes[batch.idx_mapping[:r]]
        scheduled = (linear == 0) & (cu.diff() > 1)
        available = torch.minimum(qsl.diff(), cu.diff()) - 1
        counts = torch.minimum(drafted, available.clamp_min(0)).masked_fill(~scheduled, 0).int()
        # The upstream input adapter substitutes a chain for invalid parents.
        # Restore the sentinel so no real token (including token 0) can match padding.
        nodes = torch.arange(width, device=qsl.device)
        parents = batch.spec_tree_parents[:r].masked_fill(nodes[None, :] > counts[:, None], -1)
        batch.spec_tree_parents = parents
        tree_rows = scheduled[owners]
        valid = torch.where(tree_rows, local <= counts[owners], local < linear[owners])
        positions = batch.positions[:n]
        prefix = positions[qsl[:-1].long()]
        start = prefix[owners]
        depths = torch.where(tree_rows & valid, positions - start, 0).long()
        parent = roots + parents[owners, local.clamp_max(width - 1)].clamp_min(0).long()
        return dict(
            n=n,
            n_req=r,
            max_q=self.shape.depth + 1,
            mixed=geometry.mixed,
            linear_lengths=linear,
            req_ids=owners,
            query_start_loc=qsl,
            local=local,
            prefix=prefix,
            start=start,
            depths=depths,
            ancestors=_ancestry(rows, roots, parent, depths, self.shape.depth),
            parent=parent,
            positions=positions,
            tree_rows=tree_rows,
            token_valid=valid,
            req_valid=tree_rows & valid,
            drafted=drafted,
            counts=counts,
            parents=parents[:, 1:].contiguous(),
            width=width,
            records=[],
            rings=[],
        )

    def commit_step(self, batch):
        plan = getattr(batch, "tree_plan", None)
        if plan is None:
            return
        if batch.tree_committed or batch.spec_tree_path is None:
            raise RuntimeError("Expected exactly one sampled path per DSpark verification")
        from .commit import build_descriptors, commit_rows

        path = batch.spec_tree_path
        if "bucket" in plan:
            plan = plan["bucket"]
            # Graph KV writes include padding rows; these have no accepted path.
            if plan["n_req"] > batch.num_reqs:
                path = torch.nn.functional.pad(path, (0, 0, 0, plan["n_req"] - batch.num_reqs), value=-1)
        if "descriptors" not in plan:
            if not plan["records"]:
                raise RuntimeError("DSpark target did not bind packed KV planes")
            plan["descriptors"] = build_descriptors(plan)
        commit_rows(plan, plan["descriptors"], path)
        if "tables" not in plan:
            plan.pop("bound", None)
            plan["records"].clear()
            plan["rings"].clear()
        batch.tree_committed = True
