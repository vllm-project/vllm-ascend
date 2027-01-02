# SPDX-License-Identifier: Apache-2.0
"""Private GDN workspace for the MRV2 shared tree. No request history lives here."""

import numpy as np
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.gdn import RECOVERSSM_HEAD_DIM
from vllm_ascend.ops.triton.spec_decode.tree import GROUPED_VALUE_HEADS_PER_KEY
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    GROUPED_RECORD_SIZE,
    tree_recoverssm_commit,
    tree_recoverssm_verify,
)
from vllm_ascend.ops.triton.spec_decode.tree.visit_order import (
    DUAL_MAX_SLOTS,
    DUAL_SNAPSHOT_BRANCHES,
    build_dual_tree_visit_order,
)


@triton.jit
def _stage_pages(
    src_ptr, columns_ptr, offsets_ptr, pages_ptr, roots_ptr, live_ptr, stride, SLOTS: tl.constexpr, BLOCK: tl.constexpr
):
    """Retain this cache group's pages across graph replay for the eager commit."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    active = tl.load(offsets_ptr + row + 1) > tl.load(offsets_ptr + row)
    root = tl.load(columns_ptr + row * SLOTS)
    prior = tl.load(src_ptr + row * stride + root, mask=active & (root >= 0) & (root < SLOTS), other=-1)
    tl.store(roots_ptr + row, prior)
    tl.store(live_ptr + row, (prior >= 0).to(tl.int32))
    page = tl.load(src_ptr + row * stride + cols, mask=cols < SLOTS, other=-1)
    tl.store(pages_ptr + row * SLOTS + cols, page, mask=cols < SLOTS)


def _int64_address_table(tensors: list[torch.Tensor], stride0: bool = False) -> torch.Tensor:
    """Pack per-layer base addresses (or block strides) into an int64 table.

    The checkpoint pages and replay records live in per-layer buffers owned by
    the KV cache and the attention layers respectively, so a single commit
    launch gathers their addresses from these tables instead of stacking them
    (which would copy every layer's state every step).
    """
    if not tensors:
        raise ValueError("address table needs at least one layer")
    device = tensors[0].device
    values = [t.stride(0) if stride0 else t.data_ptr() for t in tensors]
    return torch.tensor(values, dtype=torch.int64, device=device)


class RecoverSSM:
    def __init__(self, columns, *, single_page=False):
        self.single_page = single_page
        self.columns = columns
        self.capacity, self.slots = columns.shape
        if not 1 <= self.slots <= DUAL_MAX_SLOTS:
            raise ValueError("Dual-state RecoverSSM requires 1..33 slots including root")
        self.parents = torch.empty_like(columns)
        self.order = torch.full_like(columns, -1)
        self.branches = torch.empty_like(columns)
        self.states = []
        self.reset()

    def bind(self, states, *, grouped=False):
        """Allocate before capture. Cache groups may have different page strides."""
        ref = states[0]
        hv, dv, dk = ref.shape[1:]
        if ref.dtype not in (torch.float32, torch.bfloat16) or dk < 1 or dk & (dk - 1):
            raise ValueError("Expected FP32/BF16 GDN checkpoints with power-of-two key dimension")
        if any(
            x.shape[1:] != ref.shape[1:]
            or x.stride()[1:] != ref.stride()[1:]
            or x.dtype != ref.dtype
            or x.device != self.parents.device
            for x in states
        ):
            raise ValueError("Fused GDN commit requires compatible layer state layouts")
        # Hybrid cache groups can alias a base address while using disjoint
        # pages. The mixin supplies the stable layer ordinal, never a pointer key.
        self.states = states
        n = self.capacity
        # Only the current layer needs snapshots. Replay records live until sampling.
        self.snapshots = ref.new_empty((n, DUAL_SNAPSHOT_BRANCHES, hv, dv, dk), dtype=torch.float32)
        # Three corrections, one shared key, three decays, five padding floats.
        # The 520-float stride aligns every record to 32 bytes.
        if grouped and self.single_page and hv % GROUPED_VALUE_HEADS_PER_KEY == 0 and dv == dk == RECOVERSSM_HEAD_DIM:
            record_shape = (n, hv // GROUPED_VALUE_HEADS_PER_KEY, self.slots, GROUPED_RECORD_SIZE)
        else:
            record_shape = (n, hv, self.slots, dv + dk + 1)
        self.records = [ref.new_empty(record_shape, dtype=torch.float32) for _ in states]
        self.pages = [self.parents.new_empty((n, 1 if self.single_page else self.slots)) for _ in states]
        self.roots = [p[:, 0] for p in self.pages] if self.single_page else [self.parents.new_empty(n) for _ in states]
        self.live = self.parents.new_zeros((len(states), n))
        self.tables = (
            _int64_address_table(states),
            _int64_address_table(states, stride0=True),
            _int64_address_table(self.records),
            _int64_address_table(self.pages),
            _int64_address_table(self.roots),
            _int64_address_table(list(self.live.unbind())),
        )

    def reset(self):
        self.rows = 0
        self.batch_indices = None
        if self.states:
            self.live.zero_()

    def prepare(self, columns, counts, layout):
        # The framework has already stable-partitioned decode rows. Column
        # zero selects the previous checkpoint, not the root's parent.
        indices = np.flatnonzero(layout[:, 0] >= 0)
        n = self.rows = len(indices)
        if not n:
            return
        if n > self.capacity or np.any(counts[indices] >= self.slots):
            raise ValueError("Packed GDN tree exceeds configured capacity")
        if n != len(counts):
            self.batch_indices = torch.from_numpy(indices.astype(np.int64)).to(columns.device, non_blocking=True)
        offsets: np.ndarray = np.empty(n + 1, dtype=np.int32)
        offsets[:n] = layout[indices, 1]
        offsets[n] = offsets[n - 1] + counts[indices[-1]] + 1
        self.order[n:].fill_(-1)
        self.parents[:n].copy_(columns[:n])
        self.parents[:n, 0].fill_(-1)
        build_dual_tree_visit_order(
            self.parents[:n],
            torch.from_numpy(offsets).to(columns.device, non_blocking=True),
            self.order[:n],
            self.branches[:n],
        )

    def verify(self, q, k, v, g, beta, state, offsets, pages, *, layer_index):
        # Python runs only at capture for full graphs. All values needed by
        # the later eager commit must be written into stable device storage.
        if layer_index is None:
            raise RuntimeError("Tree RecoverSSM layer index was not bound during cache initialization")
        if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            raise ValueError("Expected packed Q/K/V with matching ranks of 3 or 4")
        batched = q.ndim == 4
        if batched:
            if q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1:
                raise ValueError("Expected one packed batch for tree verification")
            q, k, v = q[0], k[0], v[0]
        i = layer_index
        n = offsets.numel() - 1
        if n > self.capacity or pages.shape[0] < n or pages.shape[1] < (1 if self.single_page else self.slots):
            raise ValueError("GDN state table does not cover the verification rows")
        if pages.stride(1) != 1 or not offsets.is_contiguous():
            raise ValueError("Expected dense page columns and packed offsets")
        roots = self.roots[i][:n]
        if not self.single_page:
            _stage_pages[(n,)](
                pages,
                self.columns,
                offsets,
                self.pages[i],
                roots,
                self.live[i],
                pages.stride(0),
                self.slots,
                triton.next_power_of_2(self.slots),
            )
        out = tree_recoverssm_verify(
            g,
            beta,
            q.contiguous(),
            k.contiguous(),
            # Verify uses token and head strides, so packed V needs no copy.
            v if v.stride(-1) == 1 else v.contiguous(),
            checkpoint_state=state,
            replay_cache=self.records[i][:n],
            query_start_loc=offsets,
            root_state_indices=roots,
            source_pages=pages if self.single_page else None,
            active_rows=self.live[i, :n] if self.single_page else None,
            parent_slots=self.parents[:n],
            visit_order=self.order[:n],
            branch_index=self.branches[:n],
            snapshot_state=self.snapshots[:n],
        )
        return out.unsqueeze(0) if batched else out

    def commit(self, path, num_sampled):
        n = self.rows
        if not n:
            return
        if path is None:
            path = self.parents.new_zeros((n, 1))
            counts = self.parents.new_ones(n)
        else:
            counts = num_sampled
            if self.batch_indices is not None:
                path = path.index_select(0, self.batch_indices)
                counts = counts.index_select(0, self.batch_indices)
            path = path[:n].contiguous()
            counts = counts[:n].int().contiguous()
        tree_recoverssm_commit(
            self.states[0],
            self.records[0][:n],
            self.pages[0][:n],
            self.roots[0][:n],
            path,
            counts,
            self.live[0, :n],
            *self.tables,
        )
        self.rows = 0
