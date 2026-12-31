# SPDX-License-Identifier: Apache-2.0
from copy import copy, deepcopy

import torch
from vllm.config import SpeculativeConfig, VllmConfig
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP


def native_config(config: VllmConfig) -> VllmConfig:
    """Give QSA the native model config while keeping the shared KV registry."""
    native = copy(config)
    spec = native.speculative_config = copy(config.speculative_config)
    draft = spec.draft_model_config = copy(config.model_config)
    hf = deepcopy(draft.hf_config)
    if hf.model_type in ("qwen4_moe", "qwen4_moe_text"):
        hf.model_type = "qwen4_exp"
    draft.hf_config = SpeculativeConfig.hf_config_override(hf)
    spec.update_arch_()
    spec.method = "mtp"
    spec.custom_method = None
    # Native MTP scores only T1. During graph capture it still consumes all
    # rows in the target verification block. Rebuild the derived token grid
    # for the native method from request sizes, without mutating the target
    # grid or detaching the shared static_forward_context (KV registry).
    if config.model_config.enforce_eager:
        spec.num_speculative_tokens = 1
    else:
        native.compilation_config = copy(config.compilation_config)
        native.compilation_config.cudagraph_capture_sizes = None
        native.compilation_config.max_cudagraph_capture_size = None
    spec.model = draft.model
    return native


class Qwen4NativeMTP(NativeMTP):
    """QSA consumes the pre-mixer HC streams at the target's own positions."""

    def __init__(self, model, attn_layer_names, max_num_reqs, max_num_tokens):
        super().__init__(model, attn_layer_names, max_num_reqs, max_num_tokens)
        self.hidden = self.hidden.new_zeros(max_num_tokens, model.hc_count * model.config.hidden_size)

    def prepare(
        self,
        target_input_ids,
        target_positions,
        target_hidden,
        query_start_loc,
        idx_mapping,
        num_reqs,
        num_tokens,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
    ):
        super().prepare(
            target_input_ids,
            target_positions,
            target_hidden,
            query_start_loc,
            idx_mapping,
            num_reqs,
            num_tokens,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
        )
        # Upstream Qwen3 rotates at i+1. QSA uses position i for the same KV slot.
        self.positions[:num_tokens].copy_(target_positions[:num_tokens])

    def forward(self, num_reqs: int, num_tokens: int) -> torch.Tensor:
        sample, _ = self.model(self.input_ids[:num_tokens], self.positions[:num_tokens], self.hidden[:num_tokens])
        return sample[self.last_indices[:num_reqs]]
