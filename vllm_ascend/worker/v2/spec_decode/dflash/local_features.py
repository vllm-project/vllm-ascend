# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project sequence-parallel Qwen3.5 features before gathering DFlash context."""

from types import MethodType

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.utils import sequence_parallel_chunk


class LocalFeatures(list[torch.Tensor]):
    """Auxiliary layers sharing one padded, rank-local slice of the token axis."""


def _local_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
    """Mirror the eager Qwen3.5 decoder, gathering only the final target state."""
    if intermediate_tensors is not None:
        raise ValueError("DFlash local features require a single pipeline stage")
    hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
    hidden = sequence_parallel_chunk(hidden)
    residual = None
    features = LocalFeatures()
    self._maybe_add_hidden_state(features, 0, hidden, residual)
    for index in range(self.start_layer, self.end_layer):
        hidden, residual = self.layers[index](positions=positions, hidden_states=hidden, residual=residual)
        self._maybe_add_hidden_state(features, index + 1, hidden, residual)
    hidden, _ = self.norm(hidden, residual)
    hidden = tensor_model_parallel_all_gather(hidden.contiguous(), 0)[: positions.shape[-1]]
    return hidden, features


def enable_local_features(target: torch.nn.Module, draft: torch.nn.Module, config: VllmConfig) -> None:
    """Limit the override to a compatible decoder instance in this worker."""
    parallel = config.parallel_config
    spec = config.speculative_config
    if (
        spec is None
        or spec.method != "dflash"
        or not config.model_config.enforce_eager
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size <= 1
        or spec.draft_tensor_parallel_size != parallel.tensor_parallel_size
        or not isinstance(getattr(getattr(draft, "model", None), "fc", None), ReplicatedLinear)
    ):
        return

    decoder = _get_qwen_decoder(target)
    if decoder is not None and decoder.use_sequence_parallel and decoder.aux_hidden_state_layers:
        decoder.forward = MethodType(_local_forward, decoder)


def _get_qwen_decoder(target: torch.nn.Module) -> torch.nn.Module | None:
    # Defer model imports until a DFlash worker has loaded both models.
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

    try:
        from vllm.model_executor.models.interfaces import get_eagle_decoder
    except ImportError:
        # Older vLLM builds resolve the text decoder in the Eagle3 loader.
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import _inner_decoder as get_eagle_decoder

    decoder = get_eagle_decoder(target)
    return decoder if isinstance(decoder, Qwen3_5Model) else None


def project_local_features(draft: torch.nn.Module, features: LocalFeatures, output: torch.Tensor) -> None:
    # A replicated projection is independent across tokens. Gather one projected
    # row per token and trim SP padding only after restoring rank order.
    projected = draft.combine_hidden_states(torch.cat(features, dim=-1).to(output.dtype))
    gathered = tensor_model_parallel_all_gather(projected.contiguous(), 0)
    output.copy_(gathered[: output.shape[0]])
