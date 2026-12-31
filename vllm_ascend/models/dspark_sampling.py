# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead

from vllm_ascend.ops.triton.sample.dspark_sample import dspark_sample

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


class DSparkSamplingMixin:
    """Model hook for full-vocabulary Markov sampling on Ascend."""

    _markov_embeds: torch.Tensor | None = None

    def init_markov_sampling(self, spec: "DSparkSpeculator") -> None:
        """Reserve embedding storage for full-vocabulary probabilistic drafting."""
        self._markov_embeds = None
        head = getattr(getattr(self, "model", None), "markov_head", None)
        # A custom head may do more than a direct lookup in markov_w1.
        if (
            type(head) is not DSparkMarkovHead
            or not spec.use_draft_logits
            or spec.use_fp64_gumbel
            or spec._draft_topk is not None
            or spec.draft_watermarker is not None
            or spec.use_acceptance_estimator
            or getattr(self, "has_recurrent_markov_head", False)
        ):
            return

        self._output_transform: tuple[float, float | None] = (1.0, None)
        if hasattr(self, "apply_output_logit_transform"):
            params = getattr(self, "output_logit_transform_params", None)
            if params is None:
                return
            self._output_transform = params()

        # Muse Spark can carry an explicit all-zero offset map. Check it once
        # during loading, never during capture or decoding.
        d2t = self.draft_id_to_target_id
        if d2t is not None and (d2t.numel() != spec.vocab_size or bool(d2t.any())):
            return
        w1 = head.markov_w1.weight
        if w1.shape[0] < spec.vocab_size or not w1.is_contiguous():
            return
        # Each step consumes the previous embedding before overwriting it.
        # Only the confidence head needs to retain every step in request order.
        slots = spec.num_speculative_steps if spec.use_confidence_head else 1
        self._markov_embeds = w1.new_empty(spec.max_num_reqs, slots, w1.shape[1]).expand(
            -1, spec.num_speculative_steps, -1
        )

    def sample_markov_chain(
        self,
        spec: "DSparkSpeculator",
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return embeddings for upstream confidence scoring, or None to fall back."""
        rows, steps, vocab = base_logits.shape
        if self._markov_embeds is None or vocab != spec.vocab_size:
            return None

        w1 = self.model.markov_head.markov_w1.weight
        embeds = self._markov_embeds[:rows]
        anchors = prev if prev_indices is None else prev[prev_indices]
        torch.index_select(w1, 0, anchors, out=embeds[:, 0])
        scatter_dtype = spec._draft_scatter_buf.dtype if spec._draft_scatter_buf is not None else None
        assert spec.draft_logits is not None
        for i in range(steps):
            bias = self.markov_bias(embeds[:, i])
            next_embed = embeds[:, i + 1] if i + 1 < steps else None
            dspark_sample(
                base_logits[:, i],
                bias,
                idx_map[:, i],
                spec.temperature,
                spec.seeds,
                sample_pos[:, i],
                spec.draft_logits.values,
                spec._step_cols[i],
                out_tokens[:, i],
                w1,
                next_embed,
                *self._output_transform,
                scatter_dtype,
            )
        return embeds
