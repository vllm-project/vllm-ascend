# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Model-runner side of the fused HiSparse decode: LIM planning, eviction and MTP TopK reuse.

The model runner keeps one-line hooks that forward here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.hisparse.fused_ops import fused_decode_unsupported_reason

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class FusedHiSparseDecode:
    """Per-runner state of the fused HiSparse decode (LIM + Copy-SFA)."""

    def __init__(self, runner: Any, draft_layer_names: set[str]) -> None:
        from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
        from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe

        self.runner = runner
        layers = runner.compilation_config.static_forward_context
        if getattr(runner.speculator, "share_mtp_topk_indices", False):
            self._bind_mtp_rows(draft_layer_names)
        self.eviction_stream = bind_qlih_fe(
            layers,
            runner.ascend_config.hisparse_empty_slots,
            max_query_rows=max(
                4, 1 + ((runner.speculative_config.num_speculative_tokens if runner.speculative_config else 0) or 0)
            ),
        )
        self.plan_pipeline = AicpuPlanPipeline(layers, draft_layer_names)
        runner.model_state.hisparse_plan_pipeline = self.plan_pipeline
        if runner.speculator is not None:
            runner.speculator.hisparse_draft_pipeline = self.plan_pipeline.draft

    def prepare_dummy(self) -> None:
        """Idle DP ranks replay captured graphs without connector staging."""
        self.eviction_stream.prepare_dummy()

    def invalidate_new_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Core has removed finished/preempted requests and assigned the new
        # owners. Invalidate on admission so even same-step reuse is covered.
        resumed = getattr(scheduler_output.scheduled_cached_reqs, "resumed_req_ids", None)
        if not scheduler_output.scheduled_new_reqs and not resumed:
            return
        owners = {req.req_id for req in scheduler_output.scheduled_new_reqs}
        owners.update(resumed or ())
        mapping = self.runner.req_states.req_id_to_index
        rows = [mapping[req_id] for req_id in owners if req_id in mapping]
        if not rows:
            return
        indices = async_copy_to_gpu(np.asarray(rows, dtype=np.int64), device=self.runner.device)
        self.eviction_stream.invalidate(indices)

    def _bind_mtp_rows(self, draft_layer_names: set[str]) -> None:
        """Share the speculator's persistent last-token indices with its HiSparse layer."""
        layers = self.runner.compilation_config.static_forward_context
        drafts = []
        for name in draft_layer_names:
            if getattr(layers[name], "hisparse_cache", None) is not None:
                drafts.append(layers[name].impl)
        if len(drafts) != 1:
            raise RuntimeError(f"HiSparse fused MTP TopK reuse requires one draft attention layer, got {len(drafts)}")
        drafts[0].bind_mtp_topk(self.runner.speculator.last_token_indices)


def bind_fused_hisparse_decode(runner: Any, draft_layer_names: set[str]) -> FusedHiSparseDecode | None:
    """Bind the fused HiSparse decode for ``runner``, or ``None`` where HiSparse keeps upstream's path."""
    reason = fused_decode_unsupported_reason(runner.vllm_config)
    if reason is not None:
        logger.info("HiSparse keeps the default decode path: the fused one needs %s", reason)
        return None
    return FusedHiSparseDecode(runner, draft_layer_names)
