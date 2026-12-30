# SPDX-License-Identifier: Apache-2.0
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample


# TODO(vllm-project/vllm#71940): [PATCH] Reuse _tree_accept_kernel once supported by Triton Ascend.
@triton.jit
def _walk(
    parents,
    tokens,
    targets,
    cu,
    active,
    path,
    sampled,
    sizes,
    positions,
    logits_indices,
    idx_mapping,
    prefill_lengths,
    slots: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(cu + row)
    n = tl.load(cu + row + 1) - start
    ids = tl.arange(0, block)
    # Ascend may load bool storage as i8; masked loads require an i1 predicate.
    active_row = tl.load(active + row) != 0
    has_root = (n > 0) & active_row
    # Native gather_draft_sampled masks every child while its root is still
    # inside the prompt. Use actual GPU logit position, never CPU bounds.
    root_row = tl.load(logits_indices + start, has_root, other=0)
    root_position = tl.load(positions + root_row, has_root, other=0)
    req_index = tl.load(idx_mapping + row)
    prefill_length = tl.load(prefill_lengths + req_index, has_root & (req_index >= 0), other=0)
    valid = (ids > 0) & (ids < n) & (ids < slots) & (req_index >= 0) & (root_position >= prefill_length)
    parent = tl.load(parents + row * slots + ids, valid, other=-1)
    token = tl.load(tokens + start + ids, valid, other=-1)
    count = tl.full((), 0, tl.int32)
    node = tl.full((), 0, tl.int32)
    if active_row:
        while (count < width) & (node < n):
            target = tl.load(targets + start + node)
            tl.store(sampled + row * width + count, target)
            tl.store(path + row * width + count, node)
            node = tl.min(tl.where(valid & (parent == node) & (token == target), ids, n), 0)
            count += 1
    tl.store(sizes + row, count)


if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


# TODO(vllm-project/vllm#71940): [PATCH] Reuse TreeRejectionSampler once it supports NPU sampling and path reuse.
class TreeRejectionSampler:
    """Verify a tree against target samples and record the accepted path."""

    # TODO(vllm-project/vllm#71940): [PATCH] Inherit this flag when adopting TreeRejectionSampler.
    enable_adaptive_verification = False

    def __init__(self, sampler, max_num_reqs: int, tree_size: int, device: torch.device):
        self.sampler = sampler
        self.path = torch.empty((max_num_reqs, tree_size), dtype=torch.int32, device=device)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: "AscendInputBatch",
        draft_logits: torch.Tensor | None = None,
        num_drafts: torch.Tensor | None = None,
    ) -> SamplerOutput:
        assert num_drafts is None, "MegaTree verification does not support draft early exit"
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        num_reqs = input_batch.num_reqs
        parents = input_batch.spec_tree_parents
        assert parents is not None
        width = self.path.shape[1]
        sampled = torch.zeros((num_reqs, width), dtype=torch.long, device=logits.device)
        path = self.path[:num_reqs].fill_(-1)
        num_sampled = path.new_empty(num_reqs)
        cu = input_batch.cu_num_logits[: num_reqs + 1]
        num_logits = cu[1:] - cu[:-1]
        query_cu = input_batch.query_start_loc[: num_reqs + 1]
        is_chunked = (
            input_batch.seq_lens[:num_reqs]
            < self.sampler.req_states.prefill_len.gpu[input_batch.idx_mapping[:num_reqs]]
        )
        active = ~is_chunked & (num_logits > 0) & (query_cu[1:] > query_cu[:-1])
        sampling_states = self.sampler.sampling_states
        temperatures = sampling_states.temperature.np[input_batch.idx_mapping_np]
        if np.any(temperatures != 0):
            # Use logical positions for RNG. Sibling nodes share a position,
            # and only the row on the accepted path can supply the next token.
            target_token_ids = categorical_sample(
                logits,
                input_batch.expanded_idx_mapping,
                sampling_states.temperature.gpu,
                sampling_states.seeds.gpu,
                input_batch.positions[input_batch.logits_indices],
                apply_temperature=True,
                is_drafting=False,
                use_fp64=self.sampler.use_fp64_gumbel,
            )
        else:
            target_token_ids = logits.argmax(dim=-1)

        slots = parents.shape[1]
        _walk[(num_reqs,)](
            parents,
            input_batch.input_ids[input_batch.logits_indices],
            target_token_ids,
            cu,
            active,
            path,
            sampled,
            num_sampled,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
            slots,
            width,
            triton.next_power_of_2(slots),
        )
        num_rejected = torch.where(active, num_logits - num_sampled, 0).to(torch.int32)
        # TODO(vllm-project/vllm#71940): [PATCH] Drop this write when the upstream sampler owns the batch path.
        input_batch.spec_tree_path = path
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
