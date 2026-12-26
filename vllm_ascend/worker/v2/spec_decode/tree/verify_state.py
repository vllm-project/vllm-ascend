# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 verification lifecycle. Only the batch owns per-step state."""


class A5TreeVerifyState:
    def __init__(self, pool, shape, static_forward_context, graph_stats):
        self.pool = pool
        self.shape = shape
        self.static_forward_context = static_forward_context
        self.graph_stats = graph_stats
        self.graph_manager = None
        self.workspace = None
        self.prepare_workspace()

    def prepare_workspace(self):
        if self.workspace is None:
            from .transport import CompactQueryWorkspace

            self.workspace = CompactQueryWorkspace.allocate(
                self.pool.tokens.shape[0], self.shape.depth + 1, self.pool.tokens.device
            )

    def reset_request(self, req_index):
        from .node_pool import reset_slot

        reset_slot(self.pool, req_index)

    def prepare_step(self, batch):
        from .chain_pack import stage_tree_batch

        batch.tree_layout = None
        batch.tree_plan = None
        batch.tree_graph = None
        batch.tree_acceptance = None
        batch.tree_committed = False
        if not batch.is_dummy:
            stage_tree_batch(batch, self.pool, self.shape)

    def prepare_metadata(self, batch, tables, *, capture, full):
        manager = self.graph_manager
        full_tree = manager is not None and manager.prepare(batch, tables, capture=capture, full=full)
        if full_tree and manager.capturing:
            return manager.pending.plan, True
        plan = getattr(batch, "tree_plan", None)
        if manager is not None and not full_tree and not capture and plan is not None:
            # Mixed/truncated batches intentionally run eager. A uniform
            # verification reaching eager also indicates a descriptor miss.
            self.graph_stats.record_fallback("target")
            if not plan["mixed"] and plan["n"] == plan["n_req"] * self.shape.target_query_len:
                self.graph_stats.record_lookup("target", hit=False)
        return plan, full_tree

    def attach_metadata(self, plan, metadata, *, capture):
        from .shared_metadata import attach_tree_plan

        attach_tree_plan(plan, metadata)
        if capture:
            from vllm_ascend.models.deepseek_v41.tree_metadata import prepare_static_slots

            prepare_static_slots(plan, metadata, self.static_forward_context)

    def commit_step(self, batch, num_sampled):
        acceptance = getattr(batch, "tree_acceptance", None)
        if acceptance is None:
            return
        if getattr(batch, "tree_committed", False):
            raise RuntimeError("Tree acceptance already committed for this batch")
        from vllm_ascend.worker.v2.spec_decode.tree.commit import commit_verified

        # The async result may be a clone. Commit from the original device
        # path, without comparing counts on the host or advancing the cursor.
        batch.tree_committed = True
        commit_verified(batch, acceptance)

    def compact_step(self, batch, hidden, aux):
        from .transport import compact_context

        if batch.tree_acceptance is None:
            return
        if not batch.tree_committed:
            raise RuntimeError("Tree context compaction requires a committed path")
        self.prepare_workspace()
        compact_context(batch, hidden, aux, workspace=self.workspace, stats=self.graph_stats)

    def release(self):
        if self.graph_manager is not None:
            self.graph_manager.release_graphs()
            self.graph_manager = None
        self.workspace = None
        self.graph_stats.release_workspaces()
