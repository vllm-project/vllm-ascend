import torch

from vllm_ascend.worker.v2.spec_decode.tree.acceptance import TreeAcceptance
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import bind_linear_kv
from vllm_ascend.worker.v2.spec_decode.tree.transport import TreeRowMove, relocate_tree_rows


class TreeKVCacheCompactor:
    """Move accepted-path target KV from tree slots onto the linear prefix.

    Verification writes KV at packed ``prefix+node``. Accepted drafts
    start at ``prefix+1``; the root remains at the prefix.

    Single-stream: ``run`` after target+reject and before ``num_computed``
    increments, or deferred from the fused commit+prep graph at propose
    time. ``_compact`` runs inside that graph or eagerly; ``idx_mapping``
    / ``path_node_ids`` are copied into persistent buffers, while block
    tables and the ``num_computed`` snapshot are bound by address.
    """

    def __init__(self, runner, *, bind_groups=bind_linear_kv):
        self.runner = runner
        self.device = runner.device
        self.spec_len = runner.num_speculative_steps
        self.max_num_reqs = runner.max_num_reqs
        self._groups = None
        self.bind_groups = bind_groups
        self._staged_num_reqs = 0
        # Snapshot of num_computed taken at stage() time (pre-increment, the
        # value an eager run sees when it happens before post_update).
        # Deferred/merged replay happens after post_update, so _compact must
        # read this snapshot instead of the live tensor.
        self._num_computed_snapshot = None
        self._idx = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)
        self._path = torch.full(
            (self.max_num_reqs, self.spec_len),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self._active = torch.zeros(self.max_num_reqs, dtype=torch.bool, device=self.device)
        self._depth = torch.arange(self.spec_len, device=self.device, dtype=torch.int32) + 1

    def stage(self, idx_mapping, acceptance: TreeAcceptance) -> None:
        """Copy this step's acceptance into the persistent graph inputs.

        Also snapshots ``num_computed`` (pre-increment): the compaction runs
        either eagerly right here, or deferred from the fused commit+prep
        graph at propose time -- after ``post_update`` has incremented the
        live counter. Both must see the pre-increment value, so ``_compact``
        reads this snapshot, never the live tensor.
        """
        path_node_ids = acceptance.path_node_ids
        num_reqs = path_node_ids.shape[0]
        if num_reqs > self.max_num_reqs or path_node_ids.shape[1] != self.spec_len:
            raise RuntimeError("Accepted path exceeds KV compaction capacity")
        self._snapshot_num_computed()
        self._staged_num_reqs = num_reqs
        self._idx[:num_reqs].copy_(idx_mapping[:num_reqs])
        self._path[:num_reqs].copy_(path_node_ids[:num_reqs])
        self._active[:num_reqs].copy_(acceptance.active)

    def _snapshot_num_computed(self) -> None:
        live = self.runner.req_states.num_computed_tokens.gpu
        if self._num_computed_snapshot is None:
            self._num_computed_snapshot = torch.zeros_like(live)
        self._num_computed_snapshot.copy_(live)

    def run_staged(self) -> None:
        """Run the staged compaction eagerly (the fused commit+prep graph
        replays it otherwise)."""
        num_reqs = self._staged_num_reqs
        if num_reqs == 0:
            return
        self._staged_num_reqs = 0
        self._groups = self.bind_groups(self, num_reqs)
        self._compact(num_reqs)

    def run(self, idx_mapping, acceptance: TreeAcceptance) -> None:
        self.stage(idx_mapping, acceptance)
        self.run_staged()

    def _compact(self, num_reqs: int) -> None:
        if not self._groups:
            return
        idx = self._idx[:num_reqs]
        path = self._path[:num_reqs]
        num_computed = self._num_computed_snapshot
        nslot = num_reqs * self.spec_len
        live_req = (idx >= 0) & (idx < num_computed.shape[0])
        safe_idx = idx.clamp(0, num_computed.shape[0] - 1).long()
        prefix = num_computed[safe_idx]
        dst_pos = prefix.unsqueeze(1) + self._depth
        src_pos = prefix.unsqueeze(1) + path.clamp(min=0).to(dtype=prefix.dtype)
        present = path >= 0
        valid = present & (live_req & self._active[:num_reqs]).unsqueeze(1)
        max_pos = self.runner.max_model_len - 1
        in_range = (src_pos >= 0) & (src_pos <= max_pos) & (dst_pos >= 0) & (dst_pos <= max_pos)
        valid &= in_range
        dst_pos = dst_pos.clamp(0, max_pos)
        src_pos = src_pos.clamp(0, max_pos)
        req_f = safe_idx.unsqueeze(1).expand(num_reqs, self.spec_len)
        moves = []
        for caches, block_table, block_size, gathers in self._groups:
            max_block = block_table.shape[1] - 1
            src_bi = torch.div(src_pos, block_size, rounding_mode="floor")
            dst_bi = torch.div(dst_pos, block_size, rounding_mode="floor")
            columns_valid = (src_bi <= max_block) & (dst_bi <= max_block)
            src_block = block_table[req_f, src_bi.clamp(max=max_block)]
            dst_block = block_table[req_f, dst_bi.clamp(max=max_block)]
            src_flat = (src_block * block_size + src_pos % block_size).to(dtype=torch.long).reshape(-1)
            dst_flat = (dst_block * block_size + dst_pos % block_size).to(dtype=torch.long).reshape(-1)
            # Layers in one block-table group share the device movement plan.
            # Capacity is a host shape; payload width/dtype do not affect slots.
            indices = {}
            for cache, gather in zip(caches, gathers):
                capacity = cache.shape[0]
                if capacity not in indices:
                    pages_valid = (src_block > 0) & (dst_block > 0) & (src_block < capacity) & (dst_block < capacity)
                    keep = (valid & columns_valid & pages_valid).reshape(-1)
                    safe_src = src_flat.clamp(0, capacity * block_size - 1)
                    source = torch.stack((safe_src // block_size, safe_src % block_size), dim=1)
                    destination = torch.stack((dst_flat // block_size, dst_flat % block_size), dim=1)
                    destination = torch.where(keep.unsqueeze(1), destination, -1)
                    indices[capacity] = source, destination
                source, destination = indices[capacity]
                moves.append(TreeRowMove(cache, source, destination, gather[:nslot]))
        relocate_tree_rows(moves, deduplicate=True)
