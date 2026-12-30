# SPDX-License-Identifier: Apache-2.0
"""Per-request parents, batch-ordered inputs and graph-stable hybrid verification buffers."""

import numpy as np
import torch
from vllm.triton_utils import tl, triton


# TODO(vllm-project/vllm#71940): [PATCH] Drop this kernel when SpecTreeInputs.apply works on Triton Ascend.
@triton.jit
def _apply_parents(src, dst, mapping, qsl, cu, positions, visibility, slots: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    node = tl.arange(0, block)
    count = tl.load(cu + row + 1) - tl.load(cu + row)
    end = tl.load(qsl + row + 1)
    # Truncated verification can only expose the scheduled topological prefix.
    count = tl.minimum(count, end - tl.load(qsl + row))
    req = tl.load(mapping + row)
    parent = tl.load(src + req * slots + node, node < slots, other=-1)
    valid = (node > 0) & (node < count) & (node < slots)
    parent = tl.where(valid & (parent >= 0) & (parent < node), parent, node - 1)
    tl.store(dst + row * slots + node, parent, node < slots)
    # Walk the parent chain in registers. Parents must precede their children.
    cur = tl.where(valid, node, 0)
    depth = tl.zeros((block,), tl.int32)
    if visibility is not None:
        ancestors = tl.zeros((block,), tl.int32)
        if slots > 32:
            ancestors_hi = tl.zeros((block,), tl.int32)
    for _ in tl.range(0, count - 1):
        if visibility is not None:
            # Bit zero denotes the implicit root. Only the non-root square is stored.
            if slots > 32:
                # Each vector shift stays in [0, 31], including the high word's sign bit.
                bit = 1 << (cur & 31)
                ancestors |= tl.where(cur < 32, bit, 0)
                ancestors_hi |= tl.where(cur >= 32, bit, 0)
            else:
                ancestors |= 1 << cur
        depth += (cur > 0).to(tl.int32)
        cur = tl.maximum(tl.gather(parent, cur, 0), 0)
    if visibility is not None:
        col = tl.arange(0, block)
        if slots > 32:
            word = tl.where(col[None, :] < 32, ancestors[:, None], ancestors_hi[:, None])
            visible = (word >> (col[None, :] & 31)) & 1
        else:
            visible = (ancestors[:, None] >> col[None, :]) & 1
        offsets = (row * (slots - 1) + node[:, None] - 1) * (slots - 1) + col[None, :] - 1
        mask = (node[:, None] > 0) & (node[:, None] < slots) & (col[None, :] > 0) & (col[None, :] < slots)
        tl.store(visibility + offsets, visible, mask)
    pos = positions + end - count + node
    tl.store(pos, tl.load(pos, valid, other=0) + depth - node, valid)


# TODO(vllm-project/vllm#71940): [PATCH] Replace this adapter with SpecTreeInputs once its kernel works on Ascend.
class AscendSpecTreeInputs:
    def __init__(self, parents_by_req, input_buffers, *, track_visibility: bool = False):
        self.parents_by_req = parents_by_req
        rows, slots = parents_by_req.shape
        self.chain = torch.arange(-1, slots - 1, dtype=torch.int32, device=parents_by_req.device).repeat(rows, 1)
        self.parents = self.chain.clone()
        self.visibility = None
        if track_visibility:
            if slots > 64:
                raise ValueError("Branch visibility requires at most 64 nodes including the root")
            self.visibility = torch.zeros((rows, slots - 1, slots - 1), dtype=torch.bool, device=parents_by_req.device)
        # TODO(vllm-project/vllm#71940): [PATCH] Drop this assignment when SpecTreeInputs supplies the capture chain.
        input_buffers.spec_tree_chain = self.chain

    def apply(self, input_batch, dummy_run):
        """Called only after linear positions have been consumed by slot mapping."""
        n = input_batch.num_reqs
        if self.visibility is not None:
            input_batch.spec_tree_visibility = self.visibility[:n]
        if dummy_run or not input_batch.num_draft_tokens:
            if self.visibility is not None:
                self.visibility[:n].zero_()
            input_batch.spec_tree_parents = self.chain[: input_batch.num_reqs_after_padding]
            return
        slots = self.parents.shape[1]
        _apply_parents[(n,)](
            self.parents_by_req,
            self.parents,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.cu_num_logits,
            input_batch.positions,
            self.visibility.view(torch.int8) if self.visibility is not None else None,
            slots,
            triton.next_power_of_2(slots),
        )
        padded = input_batch.num_reqs_after_padding
        if padded > n:
            self.parents[n:padded].copy_(self.chain[n:padded])
        input_batch.spec_tree_parents = self.parents[:padded]


# TODO(vllm-project/vllm#71962): [PATCH] Share topology preparation when upstream supports packed GDN rows.
@triton.jit
def _prepare_step_kernel(
    parents,
    mapping,
    qsl,
    packed,
    history,
    columns,
    windows,
    prefix,
    slots: tl.constexpr,
    width: tl.constexpr,
):
    """One program per query. Negative packed row denotes a causal prefill."""
    row = tl.program_id(0)
    node = tl.program_id(1)
    start = tl.load(qsl + row)
    size = tl.load(qsl + row + 1) - start
    if node >= size:
        return
    group = tl.load(packed + row * 2)
    offset = tl.load(packed + row * 2 + 1)
    source = parents + row * slots
    if group >= 0:
        req = tl.maximum(0, tl.load(mapping + row))
        prior = history + req * (width - 1)
        if node == 0:
            for h in tl.static_range(width - 1):
                tl.store(prefix + group * (width - 1) + h, tl.load(prior + h))
        parent = tl.load(source + node)
        root = tl.maximum(tl.load(prior + width - 2) - (width - 2), 0)
        tl.store(columns + group * slots + node, tl.where(node == 0, root, parent))
        # Negative taps name committed history, nonnegative taps name packed activations.
        ancestor = node
        for dist in tl.static_range(width):
            tl.store(
                windows + (offset + node) * width + width - 1 - dist,
                tl.where(ancestor >= 0, offset + ancestor, ancestor),
            )
            ancestor = tl.where(ancestor >= 0, tl.load(source + tl.maximum(ancestor, 0)), ancestor - 1)


def packed_rows(counts):
    """Map batch order to the stable partition of decode rows used by GDN."""
    decode = counts >= 0
    rows = np.where(decode, np.cumsum(decode) - 1, -1)
    sizes = np.where(decode, counts + 1, 0)
    return np.stack((rows, np.cumsum(sizes) - sizes), axis=1).astype(np.int32)


# TODO(vllm-project/vllm#71962): [PATCH] Reuse TreeState once it handles batched GDN history and paths.
class AscendTreeState:
    def __init__(self, config, device, slots):
        scheduler = config.scheduler_config
        n = scheduler.max_num_seqs
        self.slots = slots
        self.path: torch.Tensor | None = None
        self.slot_mappings: torch.Tensor | None = None
        width = config.model_config.hf_text_config.linear_conv_kernel_dim
        self.width = width
        cap = min(scheduler.max_num_batched_tokens, n * slots)
        self.columns = torch.zeros((n, slots), dtype=torch.int32, device=device)
        self.windows = torch.zeros((cap, width), dtype=torch.int32, device=device)
        self.prefix = torch.zeros((n, width - 1), dtype=torch.int32, device=device)
        self.history = torch.arange(width - 1, dtype=torch.int32, device=device).repeat(n, 1)
        self.initial = self.history[0].clone()

    def prepare_step(self, batch, counts, slot_mappings):
        # Only history is indexed by request. The sampler lends its path for one step.
        self.path = None
        self.slot_mappings = slot_mappings
        n = batch.num_reqs
        counts = counts[:n]
        if not n or not np.any(counts >= 0):
            return
        packed = torch.from_numpy(packed_rows(counts)).to(self.columns.device, non_blocking=True)
        _prepare_step_kernel[(n, int(np.diff(batch.query_start_loc_np[: n + 1]).max()))](
            batch.spec_tree_parents,
            batch.idx_mapping,
            batch.query_start_loc,
            packed,
            self.history,
            self.columns,
            self.windows,
            self.prefix,
            self.slots,
            self.width,
        )
