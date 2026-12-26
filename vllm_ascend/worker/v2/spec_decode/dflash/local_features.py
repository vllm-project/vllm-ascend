# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project DFlash context at the last local Qwen3.5 feature tap."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.model_executor.layers.linear import ReplicatedLinear


@dataclass
class _LocalProjection:
    """Keep the decoder's own residual handling, sequence gather and padding trim."""

    collect: Callable[..., list[torch.Tensor]]
    draft: torch.nn.Module
    last_layer: int

    def __call__(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        features = self.collect(aux_hidden_states, layer_idx, hidden_states, residual)
        if layer_idx == self.last_layer and features:
            # Qwen keeps the same list throughout the layer loop. Replace its
            # contents so the native gather sees one hidden-width feature.
            features[:] = [self.draft.combine_hidden_states(torch.cat(features, dim=-1))]
        return features


def _get_qwen_decoder(target: torch.nn.Module) -> torch.nn.Module | None:
    # This optimization is optional on builds without the Eagle decoder API.
    try:
        from vllm.model_executor.models.qwen3_5 import Qwen3_5Model

        try:
            from vllm.model_executor.models.interfaces import get_eagle_decoder
        except ImportError:
            from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import _inner_decoder as get_eagle_decoder

        decoder = get_eagle_decoder(target)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        logger.debug("DFlash local projection unavailable for this decoder", exc_info=True)
        return None
    return decoder if isinstance(decoder, Qwen3_5Model) else None


def _supports_local_projection(config: VllmConfig) -> bool:
    parallel = getattr(config, "parallel_config", None)
    spec = config.speculative_config
    return (
        spec is not None
        and spec.method == "dflash"
        and getattr(config.model_config, "enforce_eager", False)
        and parallel is not None
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.tensor_parallel_size > 1
        and spec.draft_tensor_parallel_size == parallel.tensor_parallel_size
    )


def enable_local_projection(target: torch.nn.Module, draft: torch.nn.Module, config: VllmConfig) -> bool:
    """Adapt only this eager decoder instance, leaving the upstream forward intact."""
    # DFlash2 also uses this loader and need not expose a context FC.
    fc = getattr(getattr(draft, "model", None), "fc", None)
    if not isinstance(fc, ReplicatedLinear) or not _supports_local_projection(config):
        return False
    decoder = _get_qwen_decoder(target)
    if decoder is None or not getattr(decoder, "use_sequence_parallel", False):
        return False

    layers = getattr(decoder, "aux_hidden_state_layers", ())
    collect = getattr(decoder, "_maybe_add_hidden_state", None)
    # The native SP gather splits the packed output by the target hidden width.
    width = getattr(getattr(decoder, "config", None), "hidden_size", None)
    if (
        width is None
        or not callable(collect)
        or not layers
        or min(layers) < 0
        or max(layers) > getattr(decoder, "end_layer", -1)
        or fc.input_size != width * len(set(layers))
        or fc.output_size != width
    ):
        return False
    if isinstance(collect, _LocalProjection):
        collect = collect.collect
    decoder._maybe_add_hidden_state = _LocalProjection(collect, draft, max(layers))
    return True
