# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Verify nucleus drafts with the ordinary target's per-position RNG stream."""

import torch
from torch.nn import functional as F
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler


class LoopMaxRejectionSampler(RejectionSampler):
    def _verify(
        self,
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
        seq_lens_upper_bound_np,
    ):
        states = self.sampler.sampling_states
        slot = idx_mapping_np[0]
        if states.temperature.np[slot] == 0 or states.top_p.np[slot] >= 1:
            return super()._verify(
                logits,
                draft_logits,
                draft_sampled,
                pos,
                cu_num_logits,
                idx_mapping,
                idx_mapping_np,
                expanded_idx_mapping,
                expanded_local_pos,
                seq_lens_upper_bound_np,
            )

        # One request per batch. Each row sees the prefix through its preceding
        # input token. Once a draft differs, later rows condition on the wrong
        # prefix and only the first differing target token may be committed.
        target, processed_logits = self.sampler.sample(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            draft_sampled,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            return_logprobs=self.sampler.get_logprobs_dims(idx_mapping_np) is not None,
        )
        matches = target[:-1] == draft_sampled[1:]
        num_sampled = matches.to(torch.int32).cumprod(0).sum(dtype=torch.int32).reshape(1) + 1
        committed = torch.where(expanded_local_pos < num_sampled, target, -1)
        sampled = F.pad(committed.unsqueeze(0), (0, self.num_speculative_steps + 1 - target.numel()), value=-1)

        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled
