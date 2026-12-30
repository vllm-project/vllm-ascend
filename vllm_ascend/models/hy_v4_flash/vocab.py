# SPDX-License-Identifier: Apache-2.0
"""HY4 model-owned vocabulary projection helpers."""

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor


def _can_project_fp32_head(lm_head, hidden_states, head_dtype):
    return (
        head_dtype == torch.float32
        and hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim >= 2
        and hidden_states.numel() > 0
        and isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
        and lm_head.weight.dtype == torch.bfloat16
        and lm_head.weight.device == hidden_states.device
        and lm_head.weight.is_contiguous()
    )


def _project_fp32_head(lm_head, hidden_states):
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = torch.mm(flat, lm_head.weight.t(), out_dtype=torch.float32)
    return logits.reshape(*hidden_states.shape[:-1], -1)


def project_fp32_head(lm_head, hidden_states, head_dtype):
    """Shared-head hook: retain FP32 output without expanding BF16 vocabulary weights."""
    if _can_project_fp32_head(lm_head, hidden_states, head_dtype):
        return _project_fp32_head(lm_head, hidden_states)
    return None


class FlashLogitsProcessor(AscendLogitsProcessor):
    """Keep HY4's BF16-to-FP32 head projection in its model adapter."""

    def __init__(self, original):
        # PluggableLayer dispatches through this subclass; retain all configured state.
        self.__dict__.update(vars(original))

    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if _can_project_fp32_head(lm_head, hidden_states, self.head_dtype):
            # Retain the public hook's precedence and its TP/bias contract.
            hook = getattr(lm_head, "projection_hook", None)
            if hook is not None and lm_head.tp_size == 1 and embedding_bias is None:
                logits = hook(lm_head, hidden_states, self.head_dtype)
                if logits is not None:
                    return logits
            logits = _project_fp32_head(lm_head, hidden_states)
            if embedding_bias is not None:
                logits = logits + embedding_bias.to(torch.float32)
            return logits
        return super()._apply_head(lm_head, hidden_states, embedding_bias)
