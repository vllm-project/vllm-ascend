# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Anchor-sampled DFly with fuse012 and low-rank logit correction."""

from collections.abc import Callable, Iterable
from typing import NamedTuple, cast

import torch
from torch import nn
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlyQueryModel
from vllm.models.hy_v4.nvidia.dfly import HYV4DFlyFusion
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

from vllm_ascend.ops.vocab_parallel_embedding import (
    VocabParallelMode,
    gather_lm_head_hidden_states,
    gather_lm_head_outputs,
)
from vllm_ascend.utils import lmhead_tp_enable, vllm_version_is

from .dfly import CHECKPOINT_PREFIX, MODEL_PREFIX, FlashDFlyDraft, FlashDFlyQueryAdapter, dual_rms_concat


class DFlyFusion012(HYV4DFlyFusion):
    def __init__(self, config: HYV4Config) -> None:
        super().__init__(config, prefix=f"{MODEL_PREFIX}.mtp_fusion")
        self.gate1 = nn.Parameter(torch.empty_like(self.gate), requires_grad=False)
        self.gate2 = nn.Parameter(torch.empty_like(self.gate), requires_grad=False)
        self.register_buffer("gates", self.gate.new_empty((3, config.hidden_size)), persistent=False)

    def pack_gates(self) -> None:
        # Keep checkpoint names separate and the captured gate buffer stable across reloads.
        torch.stack((self.gate, self.gate1, self.gate2), out=self.gates)

    def forward(self, embeddings: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        """Inject the anchor/target projection into the first available query slots."""
        anchor = embeddings[:, 0]
        fused, _ = self.eh_proj(dual_rms_concat(anchor, target_hidden, self.enorm, self.hnorm))
        gates = self.gates[: embeddings.shape[1]]
        embeddings[:, : gates.shape[0]].add_(fused[:, None] * gates)
        return embeddings


class DFlyLogitCorrection(nn.Module):
    def __init__(self, config: HYV4Config, quant_config: QuantizationConfig) -> None:
        super().__init__()
        prefix = f"{MODEL_PREFIX}.logit_correction"
        hidden = config.hidden_size
        width = config.dfly_logit_correction_intermediate_size
        rank = config.dfly_logit_correction_rank
        self.hidden_norm = RMSNorm(hidden, config.rms_norm_eps)
        self.embed_norm = RMSNorm(hidden, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden * 2, [width, width], bias=False, quant_config=quant_config, prefix=f"{prefix}.gate_up_proj"
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            width, rank, bias=False, quant_config=quant_config, prefix=f"{prefix}.down_proj"
        )
        # Match the target head's vocabulary partition, including fine-grained LM-head TP.
        self.out_proj = ParallelLMHead(config.vocab_size, rank, prefix=f"{prefix}.out_proj.lm_head")
        self.slot_scale = nn.Parameter(torch.empty(config.dfly_logit_correction_num_slots), requires_grad=False)

    def forward(self, hidden: torch.Tensor, previous_embed: torch.Tensor) -> torch.Tensor:
        combined = dual_rms_concat(hidden, previous_embed, self.hidden_norm, self.embed_norm)
        gate_up, _ = self.gate_up_proj(combined)
        return self.down_proj(self.act(gate_up))[0]


class DFlyConfidenceHead(nn.Module):
    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        self.with_logit_correction = config.dfly_confidence_head_with_lc
        width = config.hidden_size
        if self.with_logit_correction:
            width += config.dfly_logit_correction_rank
        self.proj = nn.Linear(width, 1)

    def forward(self, hidden: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        features = torch.cat((hidden, latent), dim=-1) if self.with_logit_correction else hidden
        return self.proj(features).squeeze(-1).float().sigmoid()


class LocalHeadInputs(NamedTuple):
    """Unpacked inputs for a local head that needs no sampler row padding."""

    hidden: torch.Tensor
    latent: torch.Tensor
    scale: torch.Tensor


def _can_use_local_head(hidden, head, correction) -> bool:
    return (
        hidden.device.type == "npu"
        and getattr(head, "parallel_mode", None) is VocabParallelMode.STANDARD
        and head.tp_size == 1
        and correction.parallel_mode is VocabParallelMode.STANDARD
        and correction.tp_size == 1
        and not lmhead_tp_enable()
    )


class Fuse012DFlyDraft(FlashDFlyDraft):
    sample_from_anchor = True

    def _init_prediction(self, config: HYV4Config) -> None:
        self.mtp_fusion = DFlyFusion012(config)
        self.logit_correction = DFlyLogitCorrection(config, self.quant_config)
        self.confidence_head = DFlyConfidenceHead(config) if config.dfly_enable_confidence_head else None
        self.logits_processor.head_dtype = torch.float32 if config.enable_lm_head_fp32 else None

    def create_query_model(self, target, draft_tokens, sample_fn, confidence=None):
        return Fuse012DFlyQueryModel(FlashDFlyQueryAdapter(self, target), draft_tokens, sample_fn, confidence)

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        return not name.startswith(CHECKPOINT_PREFIX)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        self.mtp_fusion.pack_gates()
        return loaded

    def compute_logits(self, hidden_states: torch.Tensor | LocalHeadInputs) -> torch.Tensor:
        head = self._get_lm_head()
        correction = cast(DFlyLogitCorrection, self.logit_correction).out_proj
        shared = False
        if isinstance(hidden_states, LocalHeadInputs):
            hidden, latent, scale = hidden_states
        else:
            shared = (
                getattr(head, "parallel_mode", None) is VocabParallelMode.FINE_GRAINED
                and correction.parallel_mode is head.parallel_mode
                and correction.tp_size == head.tp_size
                and correction.tp_rank == head.tp_rank
                and correction.org_vocab_size == head.org_vocab_size
                and correction.num_embeddings_padded == head.num_embeddings_padded
                and correction.shard_indices == head.shard_indices
                and correction.output_gather_group is head.output_gather_group
            )
            # The packed operands share the sampler's row padding and graph lifetime.
            if shared:
                hidden_states = gather_lm_head_hidden_states(hidden_states)
            hidden, latent, scale = hidden_states.split(
                (self.config.hidden_size, self.config.dfly_logit_correction_rank, 1), dim=-1
            )
            latent = latent.contiguous()

        # Keep both projections and their rounding independent.
        logits = self.logits_processor(head, hidden.contiguous(), skip_gather=shared)
        delta = self.logits_processor(correction, latent, skip_gather=shared)
        corrected = torch.addcmul(logits.float(), delta.float(), scale.float())
        if shared:
            corrected = gather_lm_head_outputs(corrected, head.parallel_mode, head.output_gather_group)
            corrected = corrected[:, : self.logits_processor.org_vocab_size]
        return corrected


class Fuse012DFlyQueryModel(HYV4DFlyQueryModel):
    """Predict from the anchor, conditioning each correction on the previous token."""

    def __init__(
        self,
        model: FlashDFlyQueryAdapter,
        draft_tokens: torch.Tensor,
        sample_fn: Callable[[int, torch.Tensor | LocalHeadInputs], torch.Tensor],
        confidence: torch.Tensor | None,
    ) -> None:
        if vllm_version_is("0.36.0"):
            super().__init__(model, draft_tokens, sample_fn)
        else:
            num_speculative_steps = model.model.query_width - (0 if model.model.sample_from_anchor else 1)
            super().__init__(model, draft_tokens, sample_fn, num_speculative_steps)
        self.register_buffer("confidence", confidence, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        draft = self.model.model
        batch = active.shape[0]
        embeddings = self.model.embed_input_ids(input_ids).view(batch, self.query_width, -1)
        fused = draft.mtp_fusion(embeddings, target_hidden)
        hidden = draft(fused.flatten(0, 1), positions).view(batch, self.query_width, -1)
        head = draft._lm_head() if draft._lm_head is not None else None
        correction = draft.logit_correction.out_proj
        local = _can_use_local_head(hidden, head, correction)
        states = hidden.transpose(0, 1)
        if local:
            # Pack all slots once so the local head gets a contiguous [batch, hidden] view at every step.
            states = states.contiguous()
        previous = input_ids.view(batch, self.query_width)[:, 0].long()
        for step in range(self.query_width):
            state = states[step]
            latent = draft.logit_correction(state, self.model.embed_input_ids(previous))
            scale = draft.logit_correction.slot_scale[step].to(state.dtype).expand(batch, 1)
            # Keep packed rows for the TP sampler's synchronized padding.
            features = (
                LocalHeadInputs(state, latent, scale)
                if local and latent.dtype == state.dtype
                else torch.cat((state, latent, scale), dim=-1)
            )
            previous = self.sample_fn(step, features)
            self.draft_tokens[:batch, step] = torch.where(active, previous, -1)
            if self.confidence is not None:
                self.confidence[:batch, step] = torch.where(active, draft.confidence_head(state, latent * scale), 0.0)
        return self.draft_tokens[:batch]
