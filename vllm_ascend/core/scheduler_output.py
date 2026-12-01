# SPDX-License-Identifier: Apache-2.0
"""vLLM release/main output construction shared by copied schedulers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm_ascend.core.gdn_prefill_checkpoint_blocks import GDNPrefillCheckpointTarget

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.sched.output import IterationDetails


def make_cached_request_data(
    scheduler: Any,
    running_reqs: list,
    num_scheduled_tokens: dict[str, int],
    spec_decode_tokens: dict[str, list[int]],
    req_to_new_blocks: dict,
    iteration_details: IterationDetails | None = None,
) -> CachedRequestData:
    """Construct cached-request data using the upstream version's signature."""
    if vllm_version_is("0.34.0"):
        # v0.34.0 has no iteration-details argument yet: that landed on main
        # after the release branch was cut.
        return scheduler._make_cached_request_data(
            running_reqs, num_scheduled_tokens, spec_decode_tokens, req_to_new_blocks
        )

    return scheduler._make_cached_request_data(
        running_reqs, num_scheduled_tokens, spec_decode_tokens, req_to_new_blocks, iteration_details=iteration_details
    )

def attach_checkpoint_targets(output: SchedulerOutput, targets: tuple[GDNPrefillCheckpointTarget, ...]) -> None:
    if any(target.request_id not in output.num_scheduled_tokens for target in targets):
        raise ValueError("Checkpoint targets must belong to this scheduling step")
    output.ascend_gdn_checkpoint_targets = targets


def checkpoint_targets(output: SchedulerOutput) -> tuple[GDNPrefillCheckpointTarget, ...]:
    return getattr(output, "ascend_gdn_checkpoint_targets", ())
