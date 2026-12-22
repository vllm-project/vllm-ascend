# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Verify nucleus drafts with the ordinary target's per-position RNG stream."""

import numpy as np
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
        nucleus = (states.temperature.np[idx_mapping_np] > 0) & (states.top_p.np[idx_mapping_np] < 1)
        if nucleus.all():
            return self._verify_nucleus(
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
        if not nucleus.any():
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

        # Keep each sampling policy intact in a mixed batch. The target model
        # already ran once for the whole batch, and each span owns complete requests.
        boundaries = cu_num_logits.tolist()
        splits = np.flatnonzero(nucleus[1:] != nucleus[:-1]) + 1
        starts = [0, *splits]
        ends = [*splits, len(nucleus)]
        results = []
        for start, end in zip(starts, ends, strict=True):
            lo, hi = boundaries[start], boundaries[end]
            verify = self._verify_nucleus if nucleus[start] else super()._verify
            results.append(
                verify(
                    logits[lo:hi],
                    draft_logits,
                    draft_sampled[lo:hi],
                    pos[lo:hi],
                    cu_num_logits[start : end + 1] - lo,
                    idx_mapping[start:end],
                    idx_mapping_np[start:end],
                    expanded_idx_mapping[lo:hi],
                    expanded_local_pos[lo:hi],
                    seq_lens_upper_bound_np[start:end],
                )
            )
        return tuple(torch.cat(parts) for parts in zip(*results, strict=True))

    def _verify_nucleus(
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
        width = self.num_speculative_steps + 1
        if len(idx_mapping_np) == 1:
            matches = target[:-1] == draft_sampled[1:]
            num_sampled = matches.to(torch.int32).cumprod(0).sum(dtype=torch.int32).reshape(1) + 1
            committed = torch.where(expanded_local_pos < num_sampled, target, -1)
            sampled = F.pad(committed.unsqueeze(0), (0, width - target.numel()), value=-1)
        else:
            # Packed logits contain an anchor and the accepted-prefix candidates
            # for each request. A comparison must never cross a request boundary.
            local_pos = torch.arange(width, device=target.device)
            rows = cu_num_logits[:-1, None] + local_pos
            ends = cu_num_logits[1:, None]
            sampled = target[rows.clamp_max(target.numel() - 1)]
            next_draft = draft_sampled[(rows + 1).clamp_max(target.numel() - 1)]
            matches = (rows + 1 < ends) & (sampled == next_draft)
            num_sampled = matches.to(torch.int32).cumprod(1).sum(1, dtype=torch.int32) + 1
            sampled = torch.where(local_pos < num_sampled[:, None], sampled, -1)

        if self.sampler.trace_replay_state is not None:
            self.sampler.trace_replay_state.apply_trace_to_verified(
                sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
            )
        return processed_logits, sampled, num_sampled
