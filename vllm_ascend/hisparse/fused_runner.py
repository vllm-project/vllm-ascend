# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Model-runner side of fused HiSparse decode: LIM planning, eviction and MTP TopK reuse.

The model runner keeps one-line hooks that forward here (bind after the KV caches
are set up, prepare idle dummy runs, invalidate newly admitted requests). The
ACL graph capture reaches the plan pipeline through
``model_state.hisparse_plan_pipeline``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class FusedHiSparseDecode:
    """Per-runner state for fused HiSparse decode (LIM + Copy-SFA)."""

    def __init__(self, runner: Any, draft_layer_names: set[str]) -> None:
        from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline
        from vllm_ascend.hisparse.qlih_fe import bind_qlih_fe

        self.runner = runner
        layers = runner.compilation_config.static_forward_context
        if getattr(runner.speculator, "share_mtp_topk_indices", False):
            self._bind_mtp_rows(draft_layer_names)
        self.eviction_stream = bind_qlih_fe(layers)
        self.plan_pipeline = AicpuPlanPipeline(layers, draft_layer_names)
        runner.model_state.hisparse_plan_pipeline = self.plan_pipeline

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
        indices = None
        for _, fused in self._lim_leaders(include_draft=True):
            if indices is None:
                indices = async_copy_to_gpu(np.asarray(rows, dtype=np.int64), device=self.runner.device)
                self.eviction_stream.admit(indices)
            fused.invalidate_request_rows(indices)

    def _bind_mtp_rows(self, draft_layer_names: set[str]) -> None:
        """Share the speculator's persistent last-token indices with its HiSparse layer."""
        layers = self.runner.compilation_config.static_forward_context
        drafts = []
        for name in draft_layer_names:
            impl = getattr(layers[name], "impl", None)
            if getattr(impl, "hisparse_cache", None) is not None:
                drafts.append(impl)
        if len(drafts) != 1:
            raise RuntimeError(f"HiSparse fused MTP TopK reuse requires one draft attention layer, got {len(drafts)}")
        drafts[0].bind_mtp_topk(self.runner.speculator.last_token_indices)

    def _lim_leaders(self, *, include_draft: bool = False):
        for name, layer in self.runner.compilation_config.static_forward_context.items():
            cache = getattr(layer, "hisparse_cache", None)
            if cache is None:
                cache = getattr(getattr(layer, "impl", None), "hisparse_cache", None)
            if cache is None or not cache.runtime.is_group_leader or (cache.draft_layer and not include_draft):
                continue
            fused = getattr(cache.runtime.cache_ops, "fused", None)
            if fused is not None:
                yield name, fused


def bind_fused_hisparse_decode(runner: Any, draft_layer_names: set[str]) -> FusedHiSparseDecode | None:
    """Bind fused HiSparse decode for ``runner``, or ``None`` where it stays off."""
    from vllm_ascend.hisparse.fused_ops import fused_ops_enabled

    if not fused_ops_enabled():
        return None
    return FusedHiSparseDecode(runner, draft_layer_names)
