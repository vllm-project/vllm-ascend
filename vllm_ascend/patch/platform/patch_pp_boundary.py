# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Account for one extra in-flight batch in both EngineCore and KV sizing."""

from vllm.config import VllmConfig

_original_depth = VllmConfig.max_concurrent_batches


@property
def _pp_boundary_depth(self: VllmConfig) -> int:
    depth = _original_depth.__get__(self, type(self))
    pp = self.parallel_config.pipeline_parallel_size
    extra = self.additional_config
    if pp > 1 and depth == pp and isinstance(extra, dict):
        scheduler = extra.get("scheduler_config")
        if isinstance(scheduler, dict) and scheduler.get("enable_pp_boundary_overlap") is True:
            return pp + 1
    return depth


VllmConfig.max_concurrent_batches = _pp_boundary_depth  # type: ignore[assignment]
