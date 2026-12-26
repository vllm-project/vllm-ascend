# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree state owned by MRV2 FULL descriptors.

The native manager captures the target (including stream joins and metadata
events). Only the two operations separated from it by sampling need their
own ACL graphs. All three consume the same fixed-address verification plan.
"""

from __future__ import annotations

import torch

from .commit import build_descriptors, commit_rows
from .transport import CompactQueryWorkspace, fused_compact_tree_query_, unique_context


def _binding(tensor):
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype


class PrefixStaging:
    """Keep the rejection-corrected device prefixes, never the CPU upper bound."""

    def __init__(self, rows, width, device):
        self.prefix = torch.zeros(rows, dtype=torch.long, device=device)
        self.start = torch.zeros(rows * width, dtype=torch.long, device=device)


class GraphMetadata:
    """Compile the per-bucket copy plan once. The inactive suffix stays zero."""

    def __init__(self, plan, block_tables):
        self.capacity = plan["n_req"]
        self.width = plan["width"]
        self.live = 0
        self.tables = tuple(_binding(table) for table in block_tables)
        self.fields = tuple(
            (key, plan[key], scale)
            for scale, keys in (
                (1, ("prefix", "counts")),
                (self.width, ("start", "depths", "ancestors", "parent", "token_valid", "req_valid")),
            )
            for key in keys
        )
        self.updates = {self.capacity: tuple((key, dst) for key, dst, _ in self.fields)}

    def check_tables(self, block_tables):
        if tuple(_binding(table) for table in block_tables) != self.tables:
            raise RuntimeError("Tree graph block table binding changed. Recapture the graph.")

    def stage(self, source, rows, block_tables):
        if not 0 <= rows <= self.capacity:
            raise ValueError("Tree replay exceeds the captured bucket")
        self.check_tables(block_tables)
        if rows < self.live:
            for _, dst, scale in self.fields:
                dst[rows * scale : self.live * scale].zero_()
        self.live = rows
        if rows:
            if rows not in self.updates:
                self.updates[rows] = tuple((key, dst[: rows * scale]) for key, dst, scale in self.fields)
            for key, dst in self.updates[rows]:
                dst.copy_(source[key])


def _capture(run, stream):
    # Warm Triton before capture. The acceptance mask starts completely
    # inactive, so neither warmup nor capture can modify committed history.
    if run() is False:
        return None
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()
    return graph


class GraphNodeCommit:
    """Own the packed pointer descriptors and their backing views until release."""

    def __init__(self, plan):
        if not plan["records"]:
            raise RuntimeError("FULL tree target did not bind any packed KV planes")
        self.plan = plan
        self.descriptors = build_descriptors(plan)

    def __call__(self, endpoint, active):
        winners = self.plan["query_start_loc"][:-1] + endpoint
        active.logical_and_(self.plan["counts"] > 0)
        commit_rows(self.plan, self.descriptors, winners, active)


class TreePostGraph:
    def __init__(self, plan, stream):
        self.commit = GraphNodeCommit(plan)
        self.active = torch.zeros_like(plan["counts"], dtype=torch.bool)
        self.endpoint = torch.zeros_like(plan["counts"], dtype=torch.long)
        self.path = torch.full((plan["n_req"], plan["max_q"] - 1), -1, device=self.active.device, dtype=torch.long)
        self.graph = _capture(lambda: self.commit(self.endpoint, self.active), stream)

    def replay(self, acceptance):
        n = acceptance.active.shape[0]
        self.active[:n].copy_(acceptance.active)
        self.active[n:].zero_()
        self.endpoint[:n].copy_(acceptance.endpoint_node)
        self.path[:n].copy_(acceptance.path_node_ids)
        self.graph.replay()


class TreeQueryGraph:
    """Capture the 1D plan and UB-staged in-place gather on target output views."""

    def __init__(self, plan, post, tensors, positions, stream):
        self.bindings = tuple(_binding(x) for x in (*tensors, positions))
        self.workspace = CompactQueryWorkspace.allocate(plan["n_req"], plan["max_q"], positions.device)
        self.graph = _capture(
            lambda: fused_compact_tree_query_(
                tensors=tensors,
                path_node_ids=post.path,
                query_start_loc=plan["query_start_loc"],
                active=post.active,
                linearize_positions=positions,
                workspace=self.workspace,
            ),
            stream,
        )

    def replay(self, tensors, positions):
        if self.graph is None:
            return False
        if tuple(_binding(x) for x in (*tensors, positions)) != self.bindings:
            raise RuntimeError("Tree query graph hidden-state or position binding changed")
        self.graph.replay()
        return True


class TreeTargetGraph:
    def __init__(self, shape, batch, block_tables):
        from vllm_ascend.ascend_forward_context import TreeMC2Mask

        width = shape.target_query_len
        rows, n = batch.num_reqs, batch.num_tokens
        if rows * width != n:
            raise ValueError("Expected a uniform tree capture descriptor")
        device = batch.positions.device
        self.mc2_mask = TreeMC2Mask(n, device)
        offsets = torch.arange(n, device=device)
        staging = PrefixStaging(rows, width, device)
        self.plan = dict(
            width=width,
            n=n,
            n_req=rows,
            max_q=shape.depth + 1,
            mixed=False,
            req_cu=tuple(range(0, n + 1, width)),
            req_ids=offsets // width,
            local=offsets % width,
            query_start_loc=torch.arange(rows + 1, dtype=torch.int32, device=device) * width,
            prefix=staging.prefix,
            start=staging.start,
            positions=batch.positions[:n],
            depths=torch.zeros_like(offsets),
            parent=torch.zeros_like(offsets),
            ancestors=torch.zeros((n, shape.depth + 1), dtype=torch.long, device=device),
            counts=torch.zeros(rows, dtype=torch.int32, device=device),
            tree_rows=torch.ones(n, dtype=torch.bool, device=device),
            token_valid=torch.zeros(n, dtype=torch.bool, device=device),
            req_valid=torch.zeros(n, dtype=torch.bool, device=device),
            publish=[],
            records=[],
            rings=[],
            static_slots={},
        )
        self.metadata = GraphMetadata(self.plan, block_tables)

    def capture_tail(self, output, stream):
        hidden, aux = output if isinstance(output, tuple) else (output, ())
        n = self.plan["n"]
        tensors = [value[:n] for value in unique_context(hidden, aux)]
        self.post = TreePostGraph(self.plan, stream)
        self.query = TreeQueryGraph(self.plan, self.post, tensors, self.plan["positions"], stream)

    def _stage_target(self, batch, block_tables, *, runtime_idle):
        dummy = batch.is_dummy or runtime_idle
        rows = 0 if dummy else batch.num_reqs
        source = None if dummy else batch.tree_plan
        if rows:
            if source is None or source["mixed"] or source["n"] != rows * self.metadata.width:
                raise ValueError("Mixed or truncated tree batch dispatched to FULL")
            batch.tree_graph = self
        # Dummy capture/warmup needs a full expert workload. Only the
        # runner's runtime idle-DP context suppresses every local token.
        self.mc2_mask.stage(None if dummy else rows * self.metadata.width, runtime_idle=runtime_idle)
        if rows == self.metadata.capacity == 1:
            # No padding, table copies, or per-step view construction.
            self.metadata.check_tables(block_tables)
            for key, dst in self.metadata.updates[1]:
                dst.copy_(source[key])
            self.metadata.live = 1
            return
        self.metadata.stage(source, rows, block_tables)


class TreeFullGraphManager:
    """Bind the last (post-warmup) plan to each native capture descriptor."""

    def __init__(self, shape, stats=None):
        self.shape = shape
        self.stats = stats
        self.capturing = True
        self.targets = {}
        self.recording = None
        self.pending = None

    def prepare(self, batch, tables, *, capture, full):
        if self.capturing and capture:
            if isinstance(self.pending, TreeTargetGraph):
                self.pending.plan.clear()  # Warmup consumed this separate plan.
            self.pending = TreeTargetGraph(self.shape, batch, tables)
        elif full:
            self.pending = batch, tables
        else:
            return False
        return True

    def finish_target(self, desc):
        if not isinstance(self.pending, TreeTargetGraph) or desc.num_tokens != self.pending.plan["n"]:
            raise RuntimeError("Missing tree target capture inputs")
        self.recording = self.pending
        self.recording.stats = self.stats
        self.targets[desc] = self.pending
        self.pending = None

    def capture_tails(self, owner):
        self.recording = None
        capture_stream = getattr(owner, "capture_stream", None)
        stream = capture_stream or torch.npu.current_stream()
        graph_outputs = getattr(owner, "graph_outputs", None)
        with torch.npu.stream(stream):
            for desc, target in self.targets.items():
                # Some runners only expose shared output buffers.
                output = graph_outputs.get(desc) if graph_outputs is not None else None
                if output is None:
                    output = (owner.hidden_states, owner.aux_hidden_states)
                target.capture_tail(output, stream)
                if self.stats is not None:
                    self.stats.record_capture("post")
                    if target.query.graph is not None:
                        self.stats.record_capture("query")
                    workspace = target.query.workspace
                    self.stats.set_workspace_bytes("query", desc, workspace.src.nbytes + workspace.dst.nbytes)
        if capture_stream is not None:
            torch.npu.current_stream().wait_stream(capture_stream)
        self.capturing = False

    def stage(self, desc, *, runtime_idle):
        target = self.targets.get(desc)
        if target is None or self.pending is None:
            if self.stats is not None:
                self.stats.record_lookup("target", hit=False)
            raise RuntimeError("Missing tree graph descriptor or replay metadata")
        batch, tables = self.pending
        self.pending = None
        try:
            target._stage_target(batch, tables, runtime_idle=runtime_idle)
        except (RuntimeError, ValueError):
            if self.stats is not None:
                self.stats.record_lookup("target", hit=False)
            raise
        if self.stats is not None:
            self.stats.record_lookup("target", hit=True)

    def release_graphs(self):
        if isinstance(self.pending, TreeTargetGraph):
            # A failed native warmup can leave a plan outside targets.
            self.pending.plan.clear()
        self.pending = self.recording = None
        for target in self.targets.values():
            # Break metadata -> bound cache view -> metadata cycles, including
            # the final capture plan retained by the model state.
            target.plan.clear()
            target.post = target.query = target.mc2_mask = None
        self.targets.clear()
        self.capturing = False
