# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Model-state side of the fused HiSparse decode: LIM planning, eviction and MTP TopK reuse.

AscendModelState calls into here from its own hooks, and the models' forward hooks run the plan,
so the model runner and the graph wrapper stay unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.hisparse.fused_ops import fused_decode_unsupported_reason

if TYPE_CHECKING:
    from vllm_ascend.hisparse.plan_pipeline import AicpuPlanStream


def _hook_plan(model: torch.nn.Module, model_state: Any, *, draft: bool = False) -> None:
    """Run the plan where the model's own forward runs, inside captured graphs too.

    The hooks look the plan up on every call because each KV layout binds a new one.
    """

    def plan() -> AicpuPlanStream | None:
        fused = model_state.hisparse_fused_decode
        return None if fused is None else fused.plan_pipeline.draft if draft else fused.plan_pipeline

    def prime(module: torch.nn.Module, args: Any) -> None:
        if (pipeline := plan()) is not None:
            pipeline.prime(get_forward_context())

    def finish(module: torch.nn.Module, args: Any, output: Any) -> None:
        # Torch calls this hook with ``output=None`` when the forward, or the priming, raised.
        if (pipeline := plan()) is not None:
            pipeline.finish(failed=output is None)

    if not getattr(model, "_hisparse_plan_hooked", False):
        model._hisparse_plan_hooked = True
        model.register_forward_pre_hook(prime)
        model.register_forward_hook(finish, always_call=True)


class FusedHiSparseDecode:
    """The fused HiSparse decode (LIM + Copy-SFA) bound to one model state."""

    def __init__(self, model_state: Any, draft_layer_names: set[str]) -> None:
        from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
        from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe

        self.model_state = model_state
        speculator = model_state.speculator
        self.speculator = speculator
        layers = model_state.vllm_config.compilation_config.static_forward_context
        if getattr(speculator, "share_mtp_topk_indices", False):
            self._bind_mtp_rows(draft_layer_names)
        speculative = model_state.vllm_config.speculative_config
        self.eviction_stream = bind_qlih_fe(
            layers,
            get_ascend_config().hisparse_empty_slots,
            max_query_rows=max(4, 1 + ((speculative.num_speculative_tokens if speculative else 0) or 0)),
        )
        self.plan_pipeline = AicpuPlanPipeline(layers, draft_layer_names)
        _hook_plan(model_state.model, model_state)
        if speculator is not None:
            _hook_plan(speculator.model, model_state, draft=True)

    def prepare_dummy(self) -> None:
        """Dummy batches run with the connector disabled and stage no request rows."""
        self.eviction_stream.prepare_dummy()

    def invalidate_new_requests(self, rows: list[int]) -> None:
        """Drop the admission history of the requests that took over ``rows`` in this step."""
        indices = async_copy_to_gpu(np.asarray(rows, dtype=np.int64), device=self.model_state.device)
        self.eviction_stream.invalidate(indices)

    def _bind_mtp_rows(self, draft_layer_names: set[str]) -> None:
        """Share the speculator's persistent last-token indices with its HiSparse layer."""
        layers = self.model_state.vllm_config.compilation_config.static_forward_context
        drafts = []
        for name in draft_layer_names:
            if getattr(layers[name], "hisparse_cache", None) is not None:
                drafts.append(layers[name].impl)
        if len(drafts) != 1:
            raise RuntimeError(f"HiSparse fused MTP TopK reuse requires one draft attention layer, got {len(drafts)}")
        drafts[0].bind_mtp_topk(self.speculator.last_token_indices)


def bind_fused_hisparse_decode(model_state: Any, draft_layer_names: set[str]) -> FusedHiSparseDecode | None:
    """Bind the fused HiSparse decode for ``model_state``, or ``None`` where HiSparse keeps upstream's path."""
    reason = fused_decode_unsupported_reason(model_state.vllm_config)
    if reason is not None:
        logger.info("HiSparse keeps the default decode path: the fused one needs %s", reason)
        return None
    return FusedHiSparseDecode(model_state, draft_layer_names)
