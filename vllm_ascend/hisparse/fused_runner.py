# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Model-state side of the fused HiSparse decode: LIM planning, eviction and MTP TopK reuse.

AscendModelState calls into here from its own hooks, so the model runner stays unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.hisparse.fused_ops import fused_decode_unsupported_reason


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
        if speculator is not None:
            speculator.hisparse_draft_pipeline = self.plan_pipeline.draft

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
