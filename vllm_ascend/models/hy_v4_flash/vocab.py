# SPDX-License-Identifier: Apache-2.0
"""Prepare rank-local embedding indices for eager HY4 tensor parallelism."""

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.vocab import vocab_indices
from vllm_ascend.ops.vocab_parallel_embedding import (
    AscendLogitsProcessor,
    AscendVocabParallelEmbedding,
    VocabParallelMode,
)

from .config import uses_prefill_ops


class PrefillVocabLookup:
    """Local token lookup, with one zero row for IDs owned by another TP rank."""

    def __init__(self, layer):
        self.padding_weight_ptr = None
        weight = layer.weight
        if weight.device.type == "npu" and weight.dtype in (torch.bfloat16, torch.float16):
            rows, width = weight.shape
            storage = weight.new_empty((rows + 1, width))
            storage[rows].zero_()
            # This runs during model construction, before checkpoint loading.
            weight.data = storage[:rows]
            self.padding_weight_ptr = weight.data_ptr()

    @classmethod
    def configure(cls, layer, config):
        if (
            isinstance(layer, AscendVocabParallelEmbedding)
            and layer.parallel_mode is VocabParallelMode.STANDARD
            and layer.tp_size > 1
            and type(layer.quant_method) is UnquantizedEmbeddingMethod
            and config.model_config.enforce_eager
            and config.model_config.hf_text_config.model_type == "hy_v4_flash"
            and uses_prefill_ops(config)
            and HAS_TRITON
            and is_950()
        ):
            layer.sharded_lookup = cls(layer)

    def shard_parameters(self, layer):
        if self.padding_weight_ptr is None or layer.weight.data_ptr() != self.padding_weight_ptr:
            return None
        shard = layer.shard_indices
        added_local = shard.org_vocab_end_index - shard.org_vocab_start_index + shard.num_org_vocab_padding
        return (
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            shard.added_vocab_start_index,
            shard.added_vocab_end_index,
            added_local,
            layer.weight.shape[0],
        )

    @staticmethod
    def embed_local_indices(layer, indices):
        rows, width = layer.weight.shape
        lookup = layer.weight.as_strided((rows + 1, width), (width, 1))
        return layer._reduce_standard_embedding(torch.nn.functional.embedding(indices, lookup))

    def __call__(self, layer, tokens):
        if (
            type(layer.quant_method) is not UnquantizedEmbeddingMethod
            or tokens.device.type != "npu"
            or tokens.ndim != 1
            or tokens.numel() == 0
            or not tokens.is_contiguous()
            or tokens.dtype not in (torch.int32, torch.int64)
            or layer.weight.dtype not in (torch.bfloat16, torch.float16)
            or not layer.weight.is_contiguous()
        ):
            return layer._forward_standard(tokens)
        if layer.weight.data_ptr() == self.padding_weight_ptr:
            indices, _ = vocab_indices(tokens, layer.shard_indices, padding_index=layer.weight.shape[0])
            return self.embed_local_indices(layer, indices)
        indices, mask = vocab_indices(tokens, layer.shard_indices)
        output = layer.quant_method.embedding(layer, indices.long())
        output.masked_fill_(mask.unsqueeze(-1), 0)
        return layer._reduce_standard_embedding(output)


class FlashLogitsProcessor(AscendLogitsProcessor):
    """Keep HY4's BF16-to-FP32 head projection in its model adapter."""

    def __init__(self, original):
        # PluggableLayer dispatches through this subclass; retain all configured state.
        self.__dict__.update(vars(original))

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if (
            self.head_dtype == torch.float32
            and hidden_states.device.type == "npu"
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim >= 2
            and hidden_states.numel() > 0
            and isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
            and lm_head.weight.dtype == torch.bfloat16
            and lm_head.weight.device == hidden_states.device
            and lm_head.weight.is_contiguous()
        ):
            # Retain the public hook's precedence and its TP/bias contract.
            hook = getattr(lm_head, "projection_hook", None)
            if hook is not None and lm_head.tp_size == 1 and embedding_bias is None:
                logits = hook(lm_head, hidden_states, self.head_dtype)
                if logits is not None:
                    return logits
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            logits = torch.mm(flat, lm_head.weight.t(), out_dtype=torch.float32)
            if embedding_bias is not None:
                logits = logits + embedding_bias.to(torch.float32)
            return logits.reshape(*hidden_states.shape[:-1], -1)
        return super()._apply_head(lm_head, hidden_states, embedding_bias)
