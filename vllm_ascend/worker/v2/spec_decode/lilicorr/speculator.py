# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import torch
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import (
    LiLiCorrSpeculator,
)

from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
)


class AscendLiLiCorrSpeculator(LiLiCorrSpeculator, AscendDFlash2Speculator):
    """Keep upstream LiLiCorr scoring and reuse Ascend DFlash2 runtime guards."""

    _lmhead_tp_sample_draft_supported = False

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        # Only the captured forward reads the persistent rejection buffer.
        # Eager profiling can run before the sampler mapping is populated.
        if num_rejected is not self._num_rejected:
            return super().prepare_context_anchor(num_reqs, query_start_loc, num_rejected)
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        valid = self.anchor_valid[:num_reqs]
        torch.gt(ends, query_start_loc[:num_reqs], out=valid)
        # FIA padding can have nonempty target query spans. The draft input
        # kernel marks every sample of a padded request with state -1.
        steps = self.num_speculative_steps
        valid.logical_and_(self.sample_idx_mapping[: num_reqs * steps : steps] >= 0)
        indices = torch.where(valid, ends - 1, 0)
        normalized = self.model.model.hidden_norm(self.hidden_states.index_select(0, indices))
        # Each scorer reads only the rows prepared for this execution.
        self.anchor_hidden[:num_reqs].copy_(torch.where(valid[:, None], normalized, 0))

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        if self.context_kv_only:
            # Context-KV-only prefill never scores or samples candidates; reuse
            # the common Ascend DFlash loader before LiLiCorr's candidate
            # target-embedding and LM-head checks.
            return AscendDFlashSpeculator.load_draft_model(self, target_model, target_attn_layer_names)
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # The upstream candidate path assumes standard TP: get_top_k_tokens
        # gathers vocabulary shards only over TP, and target_embeddings receives
        # [requests, steps, topk] IDs rather than the flat token rows required by
        # Ascend's embedding exchange buffers. Reject special layouts before
        # profiling can produce partial-vocabulary candidates or fail a copy.
        # TODO: Remove this guard once LiLiCorr gathers candidates across the
        # fine-grained/PCP vocabulary shards and exchanges candidate IDs in the
        # layout expected by Ascend embeddings, with coverage for both modes.
        unsupported_modes = (VocabParallelMode.FINE_GRAINED, VocabParallelMode.PCP_X_TP)
        for name, layer in (("target embedding", self.target_embeddings), ("candidate LM head", model.lm_head)):
            if getattr(layer, "parallel_mode", None) in unsupported_modes:
                raise NotImplementedError(
                    f"LiLiCorr does not support {name} with {layer.parallel_mode.name} vocabulary sharding "
                    "on Ascend; disable fine-grained embedding/LM head TP and PCP vocabulary weight sharding. "
                    "Standard tensor parallelism is supported."
                )
        return model
