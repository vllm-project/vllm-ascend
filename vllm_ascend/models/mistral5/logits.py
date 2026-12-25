# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding

from vllm_ascend.device.device_config import is_950


class AscendMistral5LogitsProcessor(LogitsProcessor):
    """Project an unquantized BF16 head directly to FP32 on Ascend 950."""

    def _apply_head(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            self.head_dtype != torch.float32
            or hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or not isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
            or lm_head.weight.dtype != torch.bfloat16
            or not lm_head.weight.is_contiguous()
            or not is_950()
        ):
            return super()._apply_head(lm_head, hidden_states, embedding_bias)

        # The NPU matmul accumulates into FP32 without casting the vocabulary shard.
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = torch.mm(flat, lm_head.weight.t(), out_dtype=torch.float32)
        if embedding_bias is not None:
            logits = logits + embedding_bias.to(torch.float32)
        return logits.reshape(*hidden_states.shape[:-1], -1)
