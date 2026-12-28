# SPDX-License-Identifier: Apache-2.0
"""Expose short-convolution support only for the Ascend BI layer."""

import torch

from vllm_ascend.attention.batch_invariant import validate_attention_config
from vllm_ascend.batch_invariant import use_batch_invariant_impl
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLELayer
from vllm_ascend.ops.batch_invariant.ple import ple_gate


class BatchInvariantPLEBackend(AscendPLEBackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class BatchInvariantPLELayer(AscendPLELayer):
    def __init__(self, config, vllm_config, **kwargs):
        validate_attention_config(vllm_config, "PLE")
        super().__init__(config, vllm_config=vllm_config, **kwargs)

    def _apply_short_conv(self, inputs, residual, outer_residual):
        # Keep vLLM's graph boundary when its opaque short-conv op is available.
        if hasattr(torch.ops.vllm, "qwen4_exp_ple_short_conv"):
            torch.ops.vllm.qwen4_exp_ple_short_conv(inputs, residual, outer_residual, self.prefix)
        else:
            self._short_conv(inputs, residual, outer_residual)

    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        """Use the same embedding, projection and state routing with a row-local gate."""
        input_ids = input_ids.reshape(-1)
        if not self.use_sequence_parallel and input_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError("PLE expects input_ids and hidden_states to have the same token length")
        embeddings = self.ple_embedding(input_ids, query_start_loc, ngram_context)
        embeddings = self.ple_embedding.ngram_embedding.dequantize(embeddings, hidden_states.dtype)
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
        gated, conv = ple_gate(
            key,
            value,
            hidden_states,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.norm_key.eps,
        )
        if self.use_sequence_parallel:
            conv = sp_all_gather(conv)[: input_ids.shape[0]]
            output = torch.zeros_like(conv)
            self._apply_short_conv(conv, output, None)
            gated.add_(sp_shard(output))
            gated.add_(hidden_states)
        else:
            self._apply_short_conv(conv, gated, hidden_states)
        return gated

    def get_attn_backend(self) -> type[BatchInvariantPLEBackend]:
        return BatchInvariantPLEBackend


@use_batch_invariant_impl(
    "vllm.models.qwen4_exp.amd.model",
    "Qwen4ExpPLELayer",
    expected="vllm_ascend.models.qwen4_exp.model:_build_ascend_ple",
)
def build_ple(config, vllm_config, **kwargs):
    return BatchInvariantPLELayer(config, vllm_config=vllm_config, **kwargs)
