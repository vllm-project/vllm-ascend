# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.logger import logger
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import verify_tree_greedy
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class TreeRejectionSampler(RejectionSampler):
    """Verify a tree against target samples and record the accepted path."""

    def __init__(self, sampler, spec_config, device: torch.device, *, async_scheduling: bool):
        super().__init__(sampler, spec_config, device)
        self.device = device
        self._reported_draws: set[tuple[int, str]] = set()
        self.async_scheduling = async_scheduling
        self._result_buf: TreeAcceptance | None = None
        self._sampled_buf: torch.Tensor | None = None
        self._buf_cap_reqs = 0

    def _ensure_bufs(self, num_reqs: int) -> None:
        if self._result_buf is not None and num_reqs <= self._buf_cap_reqs:
            return
        self._buf_cap_reqs = max(num_reqs, self._buf_cap_reqs)
        num_reqs = self._buf_cap_reqs
        device = self.device
        self._result_buf = TreeAcceptance(
            path_node_ids=torch.empty((num_reqs, self.num_speculative_steps), dtype=torch.long, device=device),
            num_sampled=torch.empty(num_reqs, dtype=torch.int32, device=device),
            last_accepted_node_id=torch.empty(num_reqs, dtype=torch.long, device=device),
            active=torch.empty(num_reqs, dtype=torch.bool, device=device),
        )
        self._sampled_buf = torch.empty((num_reqs, self.num_speculative_steps + 1), dtype=torch.long, device=device)

    def _report_draws(self, batch, temperatures) -> None:
        # Only report full verification batches. A prefill, padded lane or
        # truncated tree cannot prove that two sampling modes ran together.
        count = batch.num_reqs
        if batch.num_draft_tokens != count * self.num_speculative_steps or (count, "mixed") in self._reported_draws:
            return
        random = int(np.count_nonzero(temperatures[:count]))
        kind = "greedy" if random == 0 else "sampled" if random == count else "mixed"
        key = (count, kind)
        if key not in self._reported_draws:
            self._reported_draws.add(key)
            logger.info(
                "GLM W16 %s verify: %d active requests, %d greedy, %d target sampled",
                kind,
                count,
                count - random,
                random,
            )

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: "AscendInputBatch",
        draft_logits: torch.Tensor | None = None,
        num_drafts: torch.Tensor | None = None,
        *,
        first_token: int | None = None,
    ) -> SamplerOutput:
        assert num_drafts is None, "MegaTree verification does not support draft early exit"
        tree = input_batch.tree_layout
        assert tree is not None
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        num_reqs = input_batch.num_reqs
        self._ensure_bufs(num_reqs)
        buf = self._result_buf
        acceptance = TreeAcceptance(
            path_node_ids=buf.path_node_ids[:num_reqs],
            num_sampled=buf.num_sampled[:num_reqs],
            last_accepted_node_id=buf.last_accepted_node_id[:num_reqs],
            active=buf.active[:num_reqs],
        )
        cu = input_batch.cu_num_logits[: num_reqs + 1]
        num_logits = cu[1:] - cu[:-1]
        query_cu = input_batch.query_start_loc[: num_reqs + 1]
        is_chunked = (
            input_batch.seq_lens[:num_reqs]
            < self.sampler.req_states.prefill_len.gpu[input_batch.idx_mapping[:num_reqs]]
        )
        acceptance.active.copy_(~is_chunked & (num_logits > 0) & (query_cu[1:] > query_cu[:-1]))
        num_verifiable_draft_nodes = tree.verifiable_draft_node_counts(query_cu, cu)
        sampled = self._sampled_buf[:num_reqs]
        sampling_states = self.sampler.sampling_states
        temperatures = sampling_states.temperature.np[input_batch.idx_mapping_np]
        if first_token is not None:
            from vllm.distributed import tensor_model_parallel_all_gather

            from vllm_ascend.ops.triton.spec_decode.tree.target_sample import merge_vocab_winners, tree_target_sample

            self._report_draws(input_batch, temperatures)
            local = tree_target_sample(
                logits,
                input_batch.expanded_idx_mapping,
                input_batch.positions[input_batch.logits_indices],
                sampling_states.temperature.gpu,
                sampling_states.seeds.gpu,
                first_token=first_token,
            )
            pairs = tensor_model_parallel_all_gather(local, dim=0)
            target_token_ids = merge_vocab_winners(pairs.view(-1, logits.shape[0], 2))
        elif np.any(temperatures != 0):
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
            tree.tokens,
            tree.first_child,
            tree.next_sibling,
            target_token_ids,
            cu,
            num_verifiable_draft_nodes,
            sampled,
            acceptance.path_node_ids,
            acceptance.num_sampled,
            acceptance.last_accepted_node_id,
            acceptance.active,
        )
        num_rejected = torch.where(acceptance.active, num_logits - acceptance.num_sampled, 0).to(torch.int32)
        input_batch.tree_acceptance = acceptance
        # AsyncOutput copies on a separate stream and can outlive this step.
        # The next verification may overwrite the scratch tensors.
        num_sampled = acceptance.num_sampled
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
