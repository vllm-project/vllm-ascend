# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared MRV2 target transform for ordinary sampling and draft verification."""

import numpy as np
import torch
from vllm import envs
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler

from vllm_ascend.utils import vllm_version_is


class AscendTopPSampler(Sampler):
    """Use the 950 TileLang transform only when the entire batch is eligible."""

    def _fused_logits(self, logits, expanded_idx_mapping, idx_mapping_np):
        states = self.sampling_states
        if (
            envs.VLLM_BATCH_INVARIANT
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or not logits.is_contiguous()
            or np.any(idx_mapping_np < 0)
            or logits.shape[1] % 64
            or logits.stride(0) % 8
            or not np.any(states.top_p.np[idx_mapping_np] < 1)
            or np.any(states.top_k.np[idx_mapping_np] != states.vocab_size)
            or np.any(states.min_p.np[idx_mapping_np] != 0)
            or states.any_greedy(idx_mapping_np)
        ):
            return None

        # Only bypass processors known to be inactive for the selected slots.
        budget = self.thinking_budget_state
        if budget.enabled and np.any(budget.use_thinking_budget[idx_mapping_np]):
            return None
        for processor in self.logits_processors:
            if type(processor) is LogitBiasState:
                active = processor.use_logit_bias
            elif type(processor) is PenaltiesState:
                active = processor.use_penalty
            elif type(processor) is BadWordsState:
                active = processor.num_bad_words.np
            else:
                return None
            if np.any(active[idx_mapping_np]):
                return None

        from vllm_ascend.ops.tilelang.target_top_p import fused_target_logits

        return fused_target_logits(logits, states.temperature.gpu, states.top_p.gpu, expanded_idx_mapping)

    def sample(self, logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, *args, **kwargs):
        processed = self._fused_logits(logits, expanded_idx_mapping, idx_mapping_np)
        if processed is None:
            return super().sample(logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, *args, **kwargs)

        # The transform already applied top-p. Keep upstream sampling and RNG.
        legacy = {"has_topp_only_rows": True} if vllm_version_is("0.35.0") else {}
        return self._sample_random(
            processed,
            expanded_idx_mapping,
            idx_mapping_np,
            pos,
            top_k=None,
            top_p=None,
            use_fused_sampler=False,
            **legacy,
        )

    def apply_sampling_params(
        self,
        logits,
        expanded_idx_mapping,
        idx_mapping,
        idx_mapping_np,
        pos,
        input_ids,
        expanded_local_pos,
        seq_lens_upper_bound_np,
        skip_top_k_top_p=False,
    ):
        # Ordinary sampling defers filtering to _sample_random on the fallback path.
        if not skip_top_k_top_p:
            processed = self._fused_logits(logits, expanded_idx_mapping, idx_mapping_np)
            if processed is not None:
                return processed
        return super().apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            seq_lens_upper_bound_np,
            skip_top_k_top_p=skip_top_k_top_p,
        )
