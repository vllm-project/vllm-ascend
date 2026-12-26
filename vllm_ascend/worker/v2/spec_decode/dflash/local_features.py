# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Project local DFlash taps before the target restores the token sequence."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.logger import logger
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import interfaces


@dataclass
class _ProjectLocalTaps:
    collect: Callable[..., list[torch.Tensor]]
    project: Callable[[torch.Tensor], torch.Tensor]
    last_layer: int
    num_taps: int
    width: int
    dtype: torch.dtype

    def __call__(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        taps = self.collect(aux_hidden_states, layer_idx, hidden_states, residual)
        if layer_idx != self.last_layer or len(taps) != self.num_taps:
            return taps

        # The decoder packs one hidden-width column per tap. Keep its gather,
        # token ordering and padding trim, even for uneven sequence shards.
        shape = (hidden_states.shape[0], self.width)
        if any(t.shape != shape or t.dtype != self.dtype for t in taps):
            return taps
        projected = self.project(torch.cat(taps, dim=-1))
        if projected.shape == shape and projected.dtype == self.dtype:
            # Some decoders ignore the collector's return value.
            taps[:] = [projected]
        return taps


def configure_local_projection(target: torch.nn.Module, draft: torch.nn.Module | None, dtype: torch.dtype) -> bool:
    """Adapt just this decoder's standard collector when all taps are local."""
    lookup = getattr(interfaces, "get_eagle_decoder", None)
    if lookup is None:
        return False
    try:
        decoder = lookup(target)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        logger.debug("DFlash could not resolve the target decoder", exc_info=True)
        return False
    if decoder is None:
        return False
    collect = decoder._maybe_add_hidden_state
    if isinstance(collect, _ProjectLocalTaps):
        # A draft reload must not retain the previous projection.
        del decoder._maybe_add_hidden_state
        collect = decoder._maybe_add_hidden_state
    if draft is None or getattr(collect, "__func__", None) is not interfaces.EagleModelMixin._maybe_add_hidden_state:
        return False

    model = getattr(draft, "model", None)
    fc = getattr(model, "fc", None)
    project = getattr(draft, "combine_hidden_states", None)
    if (
        not isinstance(fc, ReplicatedLinear)
        or not getattr(model, "use_aux_hidden_state", False)
        or not callable(project)
    ):
        return False

    layers = decoder.aux_hidden_state_layers
    width = getattr(getattr(decoder, "config", None), "hidden_size", None)
    # A single tap must remain distinguishable from a projected multi-tap
    # result. Taps relayed from earlier stages are unavailable before gather.
    if (
        len(layers) < 2
        or min(layers) < max(getattr(decoder, "start_layer", 0), getattr(decoder, "_aux_first_local_layer", 0))
        or max(layers) > getattr(decoder, "end_layer", -1)
        or not getattr(decoder, "use_sequence_parallel", False)
        or width is None
        or fc.input_size != width * len(layers)
        or fc.output_size != width
    ):
        return False
    decoder._maybe_add_hidden_state = _ProjectLocalTaps(collect, project, max(layers), len(layers), width, dtype)
    return True
