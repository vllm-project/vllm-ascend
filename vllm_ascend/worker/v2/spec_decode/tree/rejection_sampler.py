from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import verify_tree_greedy

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class TreeRejectionSampler(RejectionSampler):
    """Verify a tree against target samples and record the accepted path."""

    def __init__(self, sampler, spec_config, device: torch.device, *, async_scheduling: bool):
        super().__init__(sampler, spec_config, device)
        self.device = device
        self.async_scheduling = async_scheduling
        self._buf_cap_reqs = 0

    def _ensure_bufs(self, num_reqs: int) -> None:
        if num_reqs <= self._buf_cap_reqs:
            return
        depth = self.num_speculative_steps
        self._path = torch.empty((num_reqs, depth), dtype=torch.long, device=self.device)
        self._counts = torch.empty(num_reqs, dtype=torch.int32, device=self.device)
        self._sampled_buf = torch.empty((num_reqs, depth + 1), dtype=torch.long, device=self.device)
        self._buf_cap_reqs = num_reqs

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: "AscendInputBatch",
        draft_logits: torch.Tensor | None = None,
        num_drafts: torch.Tensor | None = None,
    ) -> SamplerOutput:
        assert num_drafts is None, "MegaTree verification does not support draft early exit"
        assert input_batch.spec_tree_parents is not None and input_batch.spec_tree_num_nodes is not None
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        num_reqs = input_batch.num_reqs
        self._ensure_bufs(num_reqs)
        path = self._path[:num_reqs]
        num_sampled = self._counts[:num_reqs]
        cu = input_batch.cu_num_logits[: num_reqs + 1]
        num_logits = cu[1:] - cu[:-1]
        query_cu = input_batch.query_start_loc[: num_reqs + 1]
        is_chunked = (
            input_batch.seq_lens[:num_reqs]
            < self.sampler.req_states.prefill_len.gpu[input_batch.idx_mapping[:num_reqs]]
        )
        active = ~is_chunked & (num_logits > 0) & (query_cu[1:] > query_cu[:-1])
        sampled = self._sampled_buf[:num_reqs]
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

        verify_tree_greedy(
            input_batch.input_ids,
            input_batch.spec_tree_parents,
            query_cu,
            target_token_ids,
            cu,
            input_batch.spec_tree_num_nodes,
            sampled,
            path,
            num_sampled,
            active,
        )
        num_rejected = torch.where(active, num_logits - num_sampled, 0).to(torch.int32)
        input_batch.spec_tree_path = path
        # AsyncOutput copies on a separate stream and can outlive this step.
        # The next verification may overwrite the scratch tensors.
        if self.async_scheduling:
            sampled = sampled.clone()
            num_sampled = num_sampled.clone()
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
